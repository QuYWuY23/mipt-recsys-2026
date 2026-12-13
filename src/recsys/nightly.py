"""Bounded temporal ranker comparison. No leaderboard submission or external data."""
from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from .data import (Catalog, History, INPUTS, load_events, merge_histories, metrics,
                   ndcg_per_user, paired_comparison, sha256, temporal_split,
                   top_indices, validate_submission, write_json)
from .retrieval import fit_knn_graphs, fit_transitions

VERSION = "nightly_als_audio_4000_v2_amp_recovery"
FEATURES = ["als_score", "audio_score", "knn_score", "transition_score",
            "artist_score", "album_score", "als_rrank", "audio_rrank",
            "als_present", "audio_present", "pool_rrank", "log_popularity",
            "log_recent", "recent_share", "log_item_recency", "cold_item",
            "log_history", "log_unique", "log_span", "log_inactive",
            "artist_count", "album_count", "artist_recency", "album_recency",
            "same_last_artist", "same_last_album", "audio_last", "audio_last5",
            "audio_profile", "audio_recent_profile"]


def now():
    return datetime.now(ZoneInfo("Europe/Moscow")).isoformat()


def check_time(deadline, reserve=0):
    if deadline is not None and time.monotonic() + reserve >= deadline:
        raise TimeoutError("Configured time budget reached; completed checkpoints retained")


def exact_top(scores, popularity, k):
    """Frozen retrieval tie order: score DESC, popularity DESC, item ID ASC."""
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < k:
        raise ValueError("Not enough unseen catalog items")
    boundary = np.partition(scores[valid], len(valid) - k)[len(valid) - k]
    above, ties = valid[scores[valid] > boundary], valid[scores[valid] == boundary]
    ties = ties[np.lexsort((ties, -popularity[ties]))][:k - len(above)]
    chosen = np.r_[above, ties]
    return chosen[np.lexsort((chosen, -popularity[chosen], -scores[chosen]))].astype(np.int32)


def round_robin(a, b, k):
    interleaved = np.column_stack((a, b)).ravel()
    _, first = np.unique(interleaved, return_index=True)
    result = interleaved[np.sort(first)[:k]]
    if len(result) != k:
        raise ValueError("Candidate union too short")
    return result


def verify_candidates(candidates, history, users):
    for start in range(0, len(users), 128):
        block = np.asarray(candidates[start:start + 128])
        if (block < 0).any() or (block >= len(history.catalog.ids)).any():
            raise ValueError("Invalid candidate code")
        if (np.diff(np.sort(block, axis=1), axis=1) <= 0).any():
            raise ValueError("Duplicate candidates")
        positions = history.positions(users[start:start + len(block)])
        if (positions < 0).any():
            raise ValueError("Missing user history")
        seen = history.x[positions].toarray().astype(bool)
        if seen[np.arange(len(block))[:, None], block].any():
            raise ValueError("Seen candidate")


class Stage:
    def __init__(self, data, out, config, cutoff, bootstrap=None, final=False):
        self.data, self.out, self.cfg = Path(data), Path(out), config
        self.cutoff, self.final = cutoff, final
        self.path = self.out / "cache" / ("final" if final else str(cutoff))
        self.path.mkdir(parents=True, exist_ok=True)
        self.catalog = Catalog(self.data / "item_features.parquet")
        events = load_events(self.data / "train.csv")
        if config.get("smoke"):
            allowed = np.sort(events.user_id.unique())[:config["smoke_history_users"]]
            events = events[events.user_id.isin(allowed)].copy()
        if final:
            test = load_events(self.data / "test.csv")
            self.sample = pd.read_csv(self.data / "sample_submission.csv", dtype={"user_id": "int32", "item_id": str})
            if config.get("smoke"):
                self.sample = self.sample[self.sample.user_id.isin(allowed)].head(config["smoke_eval_users"])
                test = test[test.user_id.isin(allowed)].copy()
            events = merge_histories(events, test)
            self.users, self.truth = self.sample.user_id.to_numpy(), None
        else:
            events, targets = temporal_split(events, cutoff, config["horizon"], config["min_history"])
            if config.get("smoke"):
                targets = targets.head(config["smoke_eval_users"])
            targets.to_parquet(self.path / "targets.parquet", index=False)
            self.users = targets.user_id.to_numpy()
            self.truth = self.catalog.encode(targets.item_id.to_numpy())
        self.history = History(events, self.catalog)
        self.positions = self.history.positions(self.users)
        if not len(self.users) or (self.positions < 0).any():
            raise ValueError("Empty/missing evaluation cohort")
        self.bootstrap = Path(bootstrap) / str(cutoff) if bootstrap and not final and not config.get("smoke") else None
        np.save(self.path / "users.npy", self.users)
        np.save(self.path / "catalog.npy", self.catalog.ids)
        if self.truth is not None:
            np.save(self.path / "truth.npy", self.truth)
        self.context20 = self.history.context(self.users, 20)
        self.context5 = self.history.context(self.users, 5)
        self.audio_profiles = self.context20 @ self.catalog.audio
        self.audio_profiles /= np.maximum(np.linalg.norm(self.audio_profiles, axis=1, keepdims=True), 1e-12)

    def fit_sources(self, deadline=None):
        check_time(deadline)
        h, cfg = self.history, self.cfg
        source = self.bootstrap if self.bootstrap and (self.bootstrap / "als.npz").exists() else self.path
        if (source / "als.npz").exists():
            with np.load(source / "als.npz") as saved:
                if not np.array_equal(saved["user_ids"], h.users) or not np.array_equal(saved["item_ids"], self.catalog.ids):
                    raise ValueError("Bootstrap factor mappings mismatch")
                self.user_factors, self.item_factors = saved["user_factors"], saved["item_factors"]
            if self.bootstrap and (source / "binary_history.npz").exists():
                if (sparse.load_npz(source / "binary_history.npz") != h.x).nnz:
                    raise ValueError("Bootstrap history mismatch")
        else:
            from implicit.cpu.als import AlternatingLeastSquares
            active = np.flatnonzero(h.popularity > 0)
            als = AlternatingLeastSquares(**cfg["als"], num_threads=cfg["threads"], random_state=cfg["seed"], dtype=np.float32)
            with threadpool_limits(cfg["threads"]):
                als.fit(h.x[:, active].tocsr(), show_progress=False)
            self.user_factors = als.user_factors
            self.item_factors = np.zeros((len(self.catalog.ids), cfg["als"]["factors"]), dtype=np.float32)
            self.item_factors[active] = als.item_factors
            np.savez_compressed(self.path / "als.npz", user_ids=h.users, item_ids=self.catalog.ids,
                                user_factors=self.user_factors, item_factors=self.item_factors)
        if (source / "itemknn_graph.npz").exists():
            self.knn = sparse.load_npz(source / "itemknn_graph.npz")
            self.transitions = sparse.load_npz(source / "transition_graph.npz")
        else:
            check_time(deadline)
            self.knn = fit_knn_graphs(h.x, [0.5], cfg["graph_neighbors"], cfg["graph_block_size"])[0.5]
            self.transitions = fit_transitions(h)
            sparse.save_npz(self.path / "itemknn_graph.npz", self.knn)
            sparse.save_npz(self.path / "transition_graph.npz", self.transitions)
        self.metadata = {}
        for field in ["artist", "album"]:
            codes = getattr(self.catalog, field)
            mass = np.sqrt(h.popularity + 1)
            forward = sparse.csr_matrix((np.ones(len(codes), dtype=np.float32), (np.arange(len(codes)), codes)))
            totals = np.bincount(codes, weights=mass)
            back = sparse.csr_matrix((mass / totals[codes], (codes, np.arange(len(codes)))))
            self.metadata[field] = (self.context20 @ forward, back)
        return self

    def source_scores(self, rows):
        h = self.history
        als = self.user_factors[self.positions[rows]] @ self.item_factors.T
        als[:, h.popularity == 0] = -1e20
        result = [als, self.audio_profiles[rows] @ self.catalog.audio.T,
                  (self.context20[rows] @ self.knn).toarray(),
                  (self.context5[rows] @ self.transitions).toarray()]
        result += [(self.metadata[f][0][rows] @ self.metadata[f][1]).toarray() for f in ["artist", "album"]]
        return result

    def prepare_candidates(self, deadline=None):
        k, n = self.cfg["k"], len(self.users)
        if (self.path / "ready.json").exists():
            self.candidates = np.load(self.path / "candidates.npy", mmap_mode="r")
            self.ranks = np.load(self.path / "ranks.npy", mmap_mode="r")
            verify_candidates(self.candidates, self.history, self.users)
            return self
        frozen = None
        if self.bootstrap and (self.bootstrap / "candidates.npy").exists():
            if not np.array_equal(np.load(self.bootstrap / "users.npy"), self.users):
                raise ValueError("Frozen candidate cohort mismatch")
            frozen = np.load(self.bootstrap / "candidates.npy", mmap_mode="r")
            if frozen.shape != (n, k):
                raise ValueError("Frozen candidate shape mismatch")
        pool = np.lib.format.open_memmap(self.path / "candidates.npy", mode="w+", dtype=np.int32, shape=(n, k))
        ranks = np.lib.format.open_memmap(self.path / "ranks.npy", mode="w+", dtype=np.uint16, shape=(n, k, 2))
        for start in range(0, n, self.cfg["batch_users"]):
            check_time(deadline)
            stop = min(start + self.cfg["batch_users"], n)
            rows = np.arange(start, stop)
            scores = [self.user_factors[self.positions[rows]] @ self.item_factors.T,
                      self.audio_profiles[rows] @ self.catalog.audio.T]
            scores[0][:, self.history.popularity == 0] = -1e20
            for matrix in scores:
                self.history.mask_seen(matrix, self.positions[rows])
            for local, row in enumerate(rows):
                lists = [exact_top(s[local], self.history.popularity, k) for s in scores]
                candidates = frozen[row] if frozen is not None else round_robin(*lists, k)
                pool[row] = candidates
                for channel in range(2):
                    lookup = np.full(len(self.catalog.ids), k + 1, dtype=np.uint16)
                    lookup[lists[channel]] = np.arange(1, k + 1)
                    ranks[row, :, channel] = lookup[candidates]
            if start == 0 or stop == n or stop % 4096 < len(rows):
                print(f"CANDIDATES {self.cutoff} {stop}/{n}", flush=True)
        pool.flush(); ranks.flush()
        self.candidates, self.ranks = pool, ranks
        verify_candidates(pool, self.history, self.users)
        info = {"version": VERSION, "cutoff": self.cutoff, "max_history_timestamp": self.history.now,
                "users": n, "k": k, "frozen_candidates": frozen is not None,
                "test_history_used": self.final, "cold_target_fraction": None if self.truth is None else
                float((self.history.popularity[self.truth] == 0).mean()),
                "recall": None if self.truth is None else float((pool == self.truth[:, None]).any(axis=1).mean())}
        if not self.final and self.history.now > self.cutoff:
            raise ValueError("Future training events")
        write_json(self.path / "ready.json", info)
        return self

    def features(self, rows, selected=None):
        """Only a bounded users × catalog score block, never all-user dense scores."""
        source = self.source_scores(rows)
        result = []
        h, cat, k = self.history, self.catalog, self.cfg["k"]
        for local, row in enumerate(rows):
            chosen = np.arange(k) if selected is None else selected[local]
            items = self.candidates[row, chosen]
            x = np.empty((len(items), len(FEATURES)), dtype=np.float32)
            for col in range(6):
                values = source[col][local, items]
                x[:, col] = np.where(values < -1e10, 0, values)
            ranks = self.ranks[row, chosen].astype(np.float32)
            x[:, 6:8] = 1 / (60 + ranks)
            x[:, 8:10] = ranks <= k
            x[:, 10] = 1 / (60 + chosen + 1)
            x[:, 11] = np.log1p(h.popularity[items])
            x[:, 12] = np.log1p(h.recent_popularity[items])
            x[:, 13] = h.recent_popularity[items] / np.maximum(h.popularity[items], 1)
            x[:, 14] = np.log1p(np.where(h.item_last_time[items] < 0, 1e9, h.now - h.item_last_time[items]))
            x[:, 15] = h.popularity[items] == 0
            history_items, times = h.sequence(self.positions[row])
            x[:, 16:20] = [np.log1p(len(history_items)), np.log1p(len(np.unique(history_items))),
                              np.log1p(times[-1] - times[0]), np.log1p(h.now - times[-1])]
            for offset, field in enumerate(["artist", "album"]):
                codes = getattr(cat, field)
                counts = np.bincount(codes[history_items], minlength=int(codes.max()) + 1)
                last = np.full(len(counts), -1, dtype=np.int32)
                np.maximum.at(last, codes[history_items], np.arange(len(history_items)))
                x[:, 20 + offset] = np.log1p(counts[codes[items]])
                x[:, 22 + offset] = np.where(last[codes[items]] >= 0, 1 / (len(history_items) - last[codes[items]]), 0)
                x[:, 24 + offset] = codes[items] == codes[history_items[-1]]
            audio = cat.audio[history_items]
            profiles = np.stack([audio[-1], audio[-5:].mean(axis=0), audio.mean(axis=0), self.audio_profiles[row]])
            profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-12)
            x[:, 26:30] = cat.audio[items] @ profiles.T
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite features")
            result.append(x)
        return np.concatenate(result)


def sampled_positions(pool, truth, negatives, seed):
    rng = np.random.default_rng(seed)
    rows, selected = [], []
    for row in range(len(pool)):
        positives = np.flatnonzero(pool[row] == truth[row])
        if not len(positives):
            continue
        other = np.flatnonzero(pool[row] != truth[row])
        hard = other[:negatives // 2]
        rest = other[len(hard):]
        random = rng.choice(rest, min(negatives - len(hard), len(rest)), replace=False)
        rows.append(row)
        selected.append(np.sort(np.r_[positives[0], hard, random]))
    return np.asarray(rows, dtype=np.int32), selected


def prepare_training(stages, path, config, deadline=None):
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    if (path / "ready.json").exists():
        return
    selections = [sampled_positions(s.candidates, s.truth, config["negatives"], config["seed"] + s.cutoff) for s in stages]
    groups = np.array([len(p) for _, selected in selections for p in selected], dtype=np.int32)
    if len(groups) == 0:
        raise ValueError("No positive training groups in natural retrieval")
    x = np.lib.format.open_memmap(path / "x.npy", mode="w+", dtype=np.float32, shape=(int(groups.sum()), len(FEATURES)))
    y = np.lib.format.open_memmap(path / "y.npy", mode="w+", dtype=np.int32, shape=(len(x),))
    cursor, audit = 0, []
    for stage, (rows, selected) in zip(stages, selections):
        audit.append({"cutoff": stage.cutoff, "label_max_timestamp": stage.cutoff + config["horizon"],
                      "groups": len(rows), "missed_groups": len(stage.users) - len(rows), "target_insertion": False})
        for start in range(0, len(rows), config["batch_users"]):
            check_time(deadline)
            batch, chosen = rows[start:start + config["batch_users"]], selected[start:start + config["batch_users"]]
            values = stage.features(batch, chosen)
            labels = np.concatenate([(stage.candidates[row, p] == stage.truth[row]).astype(np.int32) for row, p in zip(batch, chosen)])
            x[cursor:cursor + len(values)] = values; y[cursor:cursor + len(values)] = labels
            cursor += len(values)
        print(f"TRAIN FEATURES {stage.cutoff}: {len(rows)} groups", flush=True)
    x.flush(); y.flush(); np.save(path / "groups.npy", groups)
    write_json(path / "ready.json", {"rows": len(x), "groups": len(groups), "features": FEATURES,
               "negative_sampling": "half top interleaved ALS/audio, half uniform remainder", "folds": audit})


def top_predictions(stage, scores):
    result = np.empty((len(stage.users), 10), dtype=np.int32)
    for row in range(len(result)):
        candidates = stage.candidates[row]
        keep = top_indices(np.asarray(scores[row]), stage.catalog.ids[candidates], 10)
        result[row] = candidates[keep]
    return result


def score_metrics(stage, scores):
    return metrics(top_predictions(stage, scores), stage.truth)


def boost_predict(model, name, x, device, threads):
    if name.startswith("catboost"):
        # Ranker.predict omits task_type; the shared CatBoost API supports GPU inference.
        from catboost import CatBoost
        return np.asarray(CatBoost.predict(model, x, prediction_type="RawFormulaVal",
                          task_type="GPU" if device == "cuda" else "CPU", thread_count=threads), dtype=np.float32)
    if device == "cuda":
        import cupy as cp
        return cp.asnumpy(model.inplace_predict(cp.asarray(x))).astype(np.float32)
    return model.inplace_predict(x).astype(np.float32)


def score_boost(stage, model, name, device, path=None, rows=None, deadline=None):
    rows = np.arange(len(stage.users)) if rows is None else rows
    shape = (len(rows), stage.cfg["k"])
    result = np.empty(shape, dtype=np.float32) if path is None else np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, len(rows), stage.cfg["batch_users"]):
        check_time(deadline)
        batch = rows[start:start + stage.cfg["batch_users"]]
        x = stage.features(batch)
        result[start:start + len(batch)] = boost_predict(model, name, x, device, stage.cfg["threads"]).reshape(len(batch), -1)
    if path:
        result.flush()
    return result


def monitor_metric(stage, scores, rows):
    values = []
    for local, row in enumerate(rows):
        candidates = stage.candidates[row]
        keep = top_indices(scores[local], stage.catalog.ids[candidates], 10)
        values.append(ndcg_per_user(candidates[keep][None], stage.truth[row:row + 1])[0])
    return float(np.mean(values))


def train_boost(name, train_path, stage, config, device, directory, deadline, fixed_trees=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    x, y = [np.load(Path(train_path) / f"{f}.npy", mmap_mode="r") for f in ["x", "y"]]
    groups = np.load(Path(train_path) / "groups.npy")
    rng = np.random.default_rng(config["seed"])
    rows = np.sort(rng.choice(len(stage.users), min(config["monitor_users"], len(stage.users)), replace=False))
    best, stale, count, model, records = -1., 0, 0, None, []
    suffix = ".cbm" if name.startswith("catboost") else ".ubj"
    model_path = directory / ("best" + suffix)
    if name.startswith("xgboost"):
        import xgboost as xgb
        matrix = xgb.QuantileDMatrix(x, label=y, group=groups, max_bin=127, nthread=config["threads"])
    else:
        from catboost import CatBoostRanker, Pool
        pool = Pool(x, y, group_id=np.repeat(np.arange(len(groups)), groups), feature_names=FEATURES, thread_count=config["threads"])
    max_trees = fixed_trees or config["boost_max_trees"]
    while count < max_trees:
        check_time(deadline)
        started = time.monotonic()
        chunk = min(config["boost_chunk"], max_trees - count)
        if name.startswith("catboost"):
            # GPU init_model is unsupported: use bounded geometric checkpoints,
            # each fitted from scratch. CPU diagnostics exercise continuation.
            target_count = min(max_trees, max(config["boost_chunk"], count * 2)) if device == "cuda" else count + chunk
            iterations = target_count if device == "cuda" else chunk
            if fixed_trees and device == "cuda":
                target_count = iterations = fixed_trees
            current = CatBoostRanker(iterations=iterations, depth=int(name[-1]), learning_rate=config["learning_rate"],
                loss_function="YetiRank", task_type="GPU" if device == "cuda" else "CPU", devices="0",
                random_seed=config["seed"], thread_count=config["threads"], l2_leaf_reg=5,
                border_count=127, verbose=False, allow_writing_files=config.get("save_training_state", False),
                train_dir=str(directory / "catboost_info"))
            snapshot = config.get("save_training_state", False)
            current.fit(pool, init_model=model if device != "cuda" else None,
                        save_snapshot=True if snapshot else None,
                        snapshot_file=f"progress_{target_count}.cbsnapshot" if snapshot else None,
                        snapshot_interval=60 if snapshot else None)
            model = current
        else:
            params = {"objective": "rank:ndcg", "device": device, "tree_method": "hist", "max_depth": 6,
                      "max_bin": 127, "eta": config["learning_rate"], "lambda": 5., "min_child_weight": 20,
                      "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 13,
                      "seed": config["seed"], "nthread": config["threads"]}
            model = xgb.train(params, matrix, num_boost_round=chunk, xgb_model=model, verbose_eval=False)
        count = target_count if name.startswith("catboost") else count + chunk
        if fixed_trees:
            score = float(count)
        else:
            scores = score_boost(stage, model, name, device, rows=rows, deadline=deadline)
            score = monitor_metric(stage, scores, rows)
        record = {"trees": count, "monitor_ndcg10": None if fixed_trees else score, "seconds": time.monotonic() - started}
        records.append(record)
        print(name, record, flush=True)
        if score > best:
            best, best_count, stale = score, count, 0
            model.save_model(str(model_path))
            write_json(directory / "checkpoint.json", {"trees": best_count, "monitor_ndcg10": None if fixed_trees else best})
        else:
            stale += 1
        write_json(directory / "training.json", records)
        if not fixed_trees and stale >= config["boost_patience"]:
            break
        if time.monotonic() + max(record["seconds"] * 1.3, 10) >= deadline:
            if fixed_trees and count < max_trees:
                raise TimeoutError("Fixed-tree refit not completed")
            break
    if name.startswith("catboost"):
        model = CatBoostRanker(); model.load_model(str(model_path))
    else:
        model = xgb.Booster(); model.load_model(str(model_path)); model.set_param({"device": device})
    return model, best_count


def sequence_scores(stage, model, device, path=None, rows=None, deadline=None):
    import torch
    from .sequential import encode_histories
    rows = np.arange(len(stage.users)) if rows is None else rows
    tokens, lengths = encode_histories(stage.history, stage.users[rows], model.config["max_length"])
    shape = (len(rows), stage.cfg["k"])
    result = np.empty(shape, dtype=np.float32) if path is None else np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    model.eval()
    with torch.no_grad():
        bank = model.output_vectors()
        for start in range(0, len(rows), model.config["batch_size"]):
            check_time(deadline)
            batch = rows[start:start + model.config["batch_size"]]
            x = torch.from_numpy(tokens[start:start + len(batch)]).to(device)
            states = model(x)
            last = torch.as_tensor(np.maximum(lengths[start:start + len(batch)] - 1, 0), device=device)
            states = states[torch.arange(len(batch), device=device), last]
            # One context encoding/user; candidate chunks bound gather memory.
            for col in range(0, shape[1], 512):
                ids = torch.as_tensor(np.array(stage.candidates[batch, col:col + 512]), dtype=torch.long, device=device)
                scores = (states[:, None, :] * bank[ids]).sum(dim=-1)
                result[start:start + len(batch), col:col + 512] = scores.float().cpu().numpy()
    if path:
        result.flush()
    return result


def scaled_optimizer_step(model, optimizer, scaler):
    """Keep the finite-gradient gate; allow GradScaler's documented overflow skip."""
    import torch
    scaler.unscale_(optimizer)
    try:
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    except RuntimeError:
        invalid = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        previous = scaler.get_scale()
        if not scaler.is_enabled() or previous <= 1 or not invalid:
            raise
        # unscale_ already marked these gradients nonfinite. step MUST skip;
        # update reduces the scale. Never apply or clip nonfinite gradients.
        scaler.step(optimizer)
        scaler.update()
        current = scaler.get_scale()
        if current >= previous:
            raise RuntimeError("AMP overflow did not lower its scale")
        return {"stepped": False, "previous_scale": previous, "scale": current}
    scaler.step(optimizer); scaler.update()
    return {"stepped": True, "grad_norm": float(norm), "scale": scaler.get_scale()}


def train_sequence(name, stage, config, device, directory, deadline, fixed_epochs=None, resume_from=None):
    import torch
    from torch.utils.data import DataLoader
    from .sequential import SASRec, SequenceDataset
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    cfg = {**config["sasrec"], "seed": config["seed"]}
    torch.manual_seed(config["seed"])
    model = SASRec(stage.catalog, cfg, "id" if name == "sasrec_id" else "metadata_audio").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    dataset = SequenceDataset(stage.history, cfg["max_length"], config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, generator=generator, num_workers=0)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda", init_scale=cfg.get("amp_init_scale", 4096.))
    rows = np.sort(np.random.default_rng(config["seed"]).choice(len(stage.users), min(config["monitor_users"], len(stage.users)), replace=False))
    best, best_epoch, stale, log = -1., 0, 0, []
    first_epoch = 1
    if resume_from is not None:
        if fixed_epochs is None:
            raise ValueError('Checkpoint resume requires a frozen epoch count')
        checkpoint = torch.load(resume_from, map_location='cpu', weights_only=True)
        assert checkpoint['config'] == cfg and checkpoint['features'] == model.features
        assert checkpoint['training_cutoff'] == stage.cutoff
        assert checkpoint['item_ids'] == stage.catalog.ids.tolist()
        assert checkpoint['data_sha256'] == config['data_sha256']
        assert 0 < checkpoint['epoch'] <= fixed_epochs
        assert checkpoint['best_epoch'] == checkpoint['epoch'], 'Fixed-epoch checkpoint expected'
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        torch.set_rng_state(checkpoint['torch_rng'])
        generator.set_state(checkpoint['loader_rng'])
        if device == 'cuda':
            assert len(checkpoint['cuda_rng']) == torch.cuda.device_count()
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        else:
            assert not checkpoint['cuda_rng'], 'Do not silently change training device on resume'
        best, best_epoch = checkpoint['best_metric'], checkpoint['best_epoch']
        log = checkpoint['training_log']
        assert len(log) == checkpoint['epoch'] and log[-1]['epoch'] == checkpoint['epoch']
        first_epoch = checkpoint['epoch'] + 1
        # A separate output directory may not yet have the portable best model.
        torch.save({k: checkpoint[k] for k in ['state_dict','config','features','epoch',
                    'training_cutoff','item_ids','data_sha256']}, directory / 'best.pt')
        write_json(directory / 'resume.json', dict(source=str(resume_from),
                   source_sha256=sha256(resume_from), restored_epoch=checkpoint['epoch'],
                   optimizer=True, scaler=True, torch_rng=True, loader_rng=True,
                   cuda_rng=device == 'cuda', target_epochs=fixed_epochs))
        print('RESUMED SEQUENCE', stage.cutoff, 'epoch', checkpoint['epoch'], flush=True)
        del checkpoint
    for epoch in range(first_epoch, (fixed_epochs or cfg["max_epochs"]) + 1):
        started = time.monotonic(); dataset.epoch = epoch; model.train()
        total, count, skipped, consecutive = 0., 0, 0, 0
        for x, y in loader:
            check_time(deadline)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            # Chunk CE logits while accumulating the exact full-catalog gradient.
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                states = model(x); valid = y != -100
                hidden, targets = states[valid], y[valid]
                bank = model.output_vectors()
            if len(targets) == 0:
                continue
            losses = []
            for start in range(0, len(targets), cfg["ce_chunk"]):
                with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                    logits = hidden[start:start + cfg["ce_chunk"]] @ bank.T
                    loss = torch.nn.functional.cross_entropy(logits.float(), targets[start:start + cfg["ce_chunk"]], reduction="sum") / len(targets)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite sequence loss")
                losses.append(loss.detach().item())
                # Backward runs outside autocast, matching the AMP protocol.
                scaler.scale(loss).backward(retain_graph=start + cfg["ce_chunk"] < len(targets))
            step = scaled_optimizer_step(model, optimizer, scaler)
            if not step["stepped"]:
                skipped += 1; consecutive += 1
                print("AMP OVERFLOW SKIPPED", name, epoch, step, flush=True)
                if consecutive > 12:
                    raise RuntimeError("Repeated AMP overflows; no valid optimizer update")
                continue
            consecutive = 0
            with torch.no_grad():
                model.item.weight[0].zero_()
            total += sum(losses) * len(targets); count += len(targets)
        if count == 0:
            raise RuntimeError("No valid sequence training targets updated")
        if fixed_epochs:
            score = float(epoch)
        else:
            score = monitor_metric(stage, sequence_scores(stage, model, device, rows=rows, deadline=deadline), rows)
        record = {"epoch": epoch, "loss": total / max(count, 1), "monitor_ndcg10": None if fixed_epochs else score,
                  "seconds": time.monotonic() - started, "amp_skipped_batches": skipped, "amp_scale": scaler.get_scale()}
        log.append(record); print(name, record, flush=True)
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "config": cfg, "features": model.features,
                        "epoch": epoch, "training_cutoff": stage.cutoff, "item_ids": stage.catalog.ids.tolist(),
                        "data_sha256": config["data_sha256"]}, directory / "best.pt")
            write_json(directory / "checkpoint.json", {"epochs": best_epoch, "monitor_ndcg10": None if fixed_epochs else best})
        else:
            stale += 1
        write_json(directory / "training.json", log)
        if config.get("save_training_state"):
            checkpoint = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scaler": scaler.state_dict(), "epoch": epoch, "config": cfg,
                          "features": model.features, "training_cutoff": stage.cutoff,
                          "item_ids": stage.catalog.ids.tolist(), "data_sha256": config["data_sha256"],
                          "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                          "best_epoch": best_epoch, "best_metric": best, "training_log": log}
            temporary = directory / "latest.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(directory / "latest.pt")
            print("TRAINING CHECKPOINT", directory / "latest.pt", "epoch", epoch, flush=True)
        if not fixed_epochs and stale >= cfg["patience"]:
            break
        if time.monotonic() + max(record["seconds"] * 1.3, 10) >= deadline:
            if fixed_epochs and epoch < fixed_epochs:
                raise TimeoutError("Fixed-epoch refit incomplete")
            break
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=True)["state_dict"])
    return model, best_epoch


def rank_normalize(scores, candidates):
    result = np.empty(scores.shape, dtype=np.float32)
    for row in range(len(scores)):
        order = np.lexsort((candidates[row], -scores[row]))
        result[row, order] = np.arange(scores.shape[1], 0, -1, dtype=np.float32) / scores.shape[1]
    return result


def blend_scores(stage, component_paths, weights, output, deadline=None):
    inputs = [np.load(p, mmap_mode="r") for p in component_paths]
    result = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=stage.candidates.shape)
    for start in range(0, len(stage.users), 128):
        check_time(deadline)
        end = min(start + 128, len(stage.users))
        result[start:end] = sum(w * rank_normalize(np.asarray(s[start:end]), stage.candidates[start:end]) for s, w in zip(inputs, weights))
    result.flush()
    return result


def diagnostics(stage, predictions, path):
    h = stage.history
    frame = pd.DataFrame({"user_id": stage.users, "ndcg10": ndcg_per_user(predictions, stage.truth),
                          "history_length": np.diff(h.ptr)[stage.positions],
                          "target_popularity": h.popularity[stage.truth],
                          "recall4000": (stage.candidates == stage.truth[:, None]).any(axis=1)})
    frame["history_bucket"] = pd.cut(frame.history_length, [0, 10, 30, 70, np.inf]).astype(str)
    frame["target_bucket"] = pd.cut(frame.target_popularity, [-1, 0, 10, 100, 1000, np.inf]).astype(str)
    frame.to_parquet(path, index=False)
    return {col: frame.groupby(col, observed=True).agg(users=("ndcg10", "size"), ndcg10=("ndcg10", "mean"),
             recall4000=("recall4000", "mean")).reset_index().to_dict("records") for col in ["history_bucket", "target_bucket"]}


def import_reusable_run(previous, out, config):
    import ast
    import zipfile
    previous, out = Path(previous), Path(out)
    old = json.loads((previous / "config.json").read_text())
    # AMP recovery affects only neural training; all feature/retrieval contracts
    # and booster hyperparameters must be identical before accepting old weights.
    changed = {k for k in set(old) | set(config) if old.get(k) != config.get(k)}
    if changed - {"reuse_from", "sasrec", "budget_seconds"}:
        raise ValueError(f"Reuse configuration mismatch: {changed}")
    if config["budget_seconds"] > old["budget_seconds"]:
        raise ValueError("Repair cannot expand the agreed run budget")
    a, b = dict(old["sasrec"]), dict(config["sasrec"])
    a.pop("amp_init_scale", None); b.pop("amp_init_scale", None)
    if a != b:
        raise ValueError("Neural architecture changed during repair")
    feature_info = json.loads((previous / "training_early/ready.json").read_text())
    if feature_info["features"] != FEATURES:
        raise ValueError("Reuse feature names/order changed")
    summary = json.loads((previous / "summary.json").read_text())
    if summary["status"] not in ["completed", "completed_with_failures", "smoke_completed"]:
        raise ValueError("Reuse requires terminal outputs with a completed final CSV")
    if any(not f["name"].startswith("sasrec") for f in summary["failures"]):
        raise ValueError("The source run has failures outside the repaired neural path")
    if not config.get("smoke") and summary["device"] != "cuda":
        raise ValueError("Full comparison requires GPU-trained reusable boosters")
    source_hashes = {k.replace("\\", "/"): v for k, v in json.loads((previous / "code_sha256.json").read_text()).items()}
    package_root = Path(__file__).resolve().parents[2]
    for filename in ["src/recsys/data.py", "src/recsys/retrieval.py", "src/recsys/sequential.py"]:
        if source_hashes[filename] != sha256(package_root / filename):
            raise ValueError(f"Reuse code contract changed: {filename}")
    with zipfile.ZipFile(previous / "code_snapshot.zip") as archive:
        old_tree = ast.parse(archive.read("src/recsys/nightly.py").decode())
    new_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for name in ["Stage", "exact_top", "round_robin", "sampled_positions", "prepare_training", "train_boost", "score_boost", "boost_predict"]:
        a = next(n for n in old_tree.body if getattr(n, "name", None) == name)
        b = next(n for n in new_tree.body if getattr(n, "name", None) == name)
        if ast.dump(a) != ast.dump(b):
            raise ValueError(f"Reuse feature/booster function changed: {name}")
    imported = []
    for folder in ["cache", "training_early", "training_refit", "training_final"]:
        source = previous / folder
        if source.exists():
            shutil.copytree(source, out / folder)
    for phase in ["tune", "confirm", "final"]:
        source = previous / phase
        if not source.exists(): continue
        for model in source.iterdir():
            if model.is_dir() and not model.name.startswith("sasrec") and (model / "scores.npy").is_file():
                destination = out / phase / model.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(model, destination)
                imported.append({"phase": phase, "name": model.name,
                                 "files_sha256": {p.name: sha256(p) for p in destination.iterdir() if p.is_file()}})
    provenance = {"source": str(previous), "source_summary_sha256": sha256(previous / "summary.json"),
                  "source_code_sha256": source_hashes, "models": imported,
                  "neural_checkpoints_reused": False}
    write_json(out / "reuse_provenance.json", provenance)
    return provenance


def reusable_boost(directory, name, stage, expected_count=None):
    if name.startswith("sasrec"):
        return None
    directory = Path(directory)
    if not (directory / "scores.npy").is_file(): return None
    checkpoint = json.loads((directory / "checkpoint.json").read_text())
    if expected_count is not None and checkpoint["trees"] != expected_count:
        return None
    values = np.load(directory / "scores.npy", mmap_mode="r")
    if values.shape != stage.candidates.shape:
        raise ValueError("Reused score cohort/shape mismatch")
    return values, checkpoint["trees"]


def run_night(data, out, config, bootstrap=None, device="cuda"):
    import psutil
    import torch
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); deadline = started + config["budget_seconds"]
    report = {"run_id": out.name, "status": "running", "version": VERSION, "date_moscow": now(),
              "smoke_only": bool(config.get("smoke")), "device": device, "models": {}, "failures": [],
              "kaggle_public_score": None, "kaggle_private_score": None, "kaggle_submitted": False}
    write_json(out / "config.json", config)
    fingerprints = {f: sha256(Path(data) / f) for f in INPUTS}
    if fingerprints != config["data_sha256"]:
        raise ValueError("Input fingerprints differ from frozen project data")
    write_json(out / "fingerprints.json", fingerprints)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU run requested; CUDA unavailable. No silent CPU fallback.")
    torch.set_num_threads(config["threads"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    report["resources"] = {"cpu_logical": psutil.cpu_count(), "ram_available_gib": psutil.virtual_memory().available / 2**30,
        "disk_free_gib": psutil.disk_usage(str(out)).free / 2**30, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30 if device == "cuda" else None}
    print("ENVIRONMENT", report["resources"], flush=True)
    try:
        if config.get("reuse_from"):
            report["reuse"] = import_reusable_run(config["reuse_from"], out, config)
        # Training windows end before the tuning context cutoff, including labels.
        if any(c + config["horizon"] > config["tune_cutoff"] for c in config["train_cutoffs"]):
            raise ValueError("Ranker labels cross tuning cutoff")
        prep_deadline = min(deadline, started + config["prepare_seconds"])
        training_stages = [Stage(data, out, config, c, bootstrap).fit_sources(prep_deadline).prepare_candidates(prep_deadline)
                           for c in config["train_cutoffs"]]
        prepare_training(training_stages, out / "training_early", config, prep_deadline)
        del training_stages; gc.collect()
        tune = Stage(data, out, config, config["tune_cutoff"], bootstrap).fit_sources(prep_deadline).prepare_candidates(prep_deadline)
        baseline = (1 / (60 + tune.ranks.astype(np.float32))).sum(axis=2)
        report["tune_baseline"] = score_metrics(tune, baseline)
        del baseline
        reports = []
        for name in config["models"]:
            model_dir = out / "tune" / name; model_dir.mkdir(parents=True, exist_ok=True)
            model_deadline = min(deadline - config["final_reserve_seconds"], time.monotonic() + config["tune_model_seconds"])
            try:
                check_time(model_deadline)
                # Leave time after monitored training to score every candidate/user.
                train_end = model_deadline - max(10, config["tune_model_seconds"] * .2)
                reused = reusable_boost(model_dir, name, tune)
                if reused is not None:
                    scores, count = reused
                elif name.startswith("sasrec"):
                    model, count = train_sequence(name, tune, config, device, model_dir, train_end)
                    scores = sequence_scores(tune, model, device, model_dir / "scores.npy", deadline=model_deadline)
                else:
                    model, count = train_boost(name, out / "training_early", tune, config, device, model_dir, train_end)
                    scores = score_boost(tune, model, name, device, model_dir / "scores.npy", deadline=model_deadline)
                info = {"name": name, "count": count, **score_metrics(tune, scores), "status": "completed", "reused": reused is not None}
                write_json(model_dir / "result.json", info); reports.append(info); report["models"][name] = info
                print("TUNE RESULT", info, flush=True)
            except Exception:
                failure = {"name": name, "stage": "tune", "error": traceback.format_exc()}
                report["failures"].append(failure); write_json(model_dir / "failure.json", failure)
                print("MODEL FAILED", failure, flush=True)
            finally:
                if "model" in locals(): del model
                if "scores" in locals(): del scores
                gc.collect()
                if device == "cuda": torch.cuda.empty_cache()
                write_json(out / "summary.json", report)
        if not reports:
            raise RuntimeError("All candidate models failed")
        # Family shortlist and blend weights depend only on tuning predictions.
        best = max(reports, key=lambda x: x["ndcg10"])
        recipe = {"components": [best["name"]], "weights": [1.], "tune_ndcg10": best["ndcg10"]}
        trees = [r for r in reports if not r["name"].startswith("sasrec")]
        neural = [r for r in reports if r["name"].startswith("sasrec")]
        blends = []
        if trees and neural:
            a, b = max(trees, key=lambda r: r["ndcg10"]), max(neural, key=lambda r: r["ndcg10"])
            for weight in config["blend_weights"]:
                path = out / f"blend_{weight}.npy"
                scores = blend_scores(tune, [out / "tune" / n / "scores.npy" for n in [a["name"], b["name"]]],
                                      [weight, 1 - weight], path, deadline)
                value = score_metrics(tune, scores)["ndcg10"]
                candidate = {"components": [a["name"], b["name"]], "weights": [weight, 1 - weight], "tune_ndcg10": value}
                blends.append(candidate)
                if value > recipe["tune_ndcg10"]: recipe = candidate
                del scores; path.unlink()
        selection = {"recipe": recipe, "counts": {r["name"]: r["count"] for r in reports}, "tune_models": reports,
                     "blends": blends, "selection_cutoff": config["tune_cutoff"], "confirmation_used": False,
                     "created_moscow": now(), "monitor_users": min(config["monitor_users"], len(tune.users)),
                     "monitor_note": "Iteration/epoch stopping on a fixed user subset, each scored over all 4000; model selection on full cohort."}
        write_json(out / "frozen_selection.json", selection)
        report["selection"] = selection
        # Add the tuning labeled window only AFTER the configuration was frozen.
        training_stages = [Stage(data, out, config, c, bootstrap).fit_sources(deadline).prepare_candidates(deadline)
                           for c in config["train_cutoffs"]]
        prepare_training(training_stages + [tune], out / "training_refit", config, deadline)
        del training_stages, tune; gc.collect()
        confirm = Stage(data, out, config, config["confirm_cutoff"], bootstrap).fit_sources(deadline).prepare_candidates(deadline)
        if config["tune_cutoff"] + config["horizon"] > config["confirm_cutoff"]:
            raise ValueError("Refit labels cross confirmation cutoff")
        confirm_paths = {}
        finalists = list(dict.fromkeys(recipe["components"] +
                         ([max(trees, key=lambda r: r["ndcg10"])["name"]] if trees else []) +
                         ([max(neural, key=lambda r: r["ndcg10"])["name"]] if neural else [])))
        for name in finalists:
            d = out / "confirm" / name; d.mkdir(parents=True, exist_ok=True)
            end = min(deadline - config["final_reserve_seconds"], time.monotonic() + config["refit_model_seconds"])
            count = selection["counts"][name]
            reused = reusable_boost(d, name, confirm, count)
            if reused is not None:
                scores, _ = reused
            elif name.startswith("sasrec"):
                model, _ = train_sequence(name, confirm, config, device, d, end, fixed_epochs=count)
                scores = sequence_scores(confirm, model, device, d / "scores.npy", deadline=end)
            else:
                model, _ = train_boost(name, out / "training_refit", confirm, config, device, d, end, fixed_trees=count)
                scores = score_boost(confirm, model, name, device, d / "scores.npy", deadline=end)
            write_json(d / "result.json", {"name": name, "count": count, **score_metrics(confirm, scores)})
            confirm_paths[name] = d / "scores.npy"
            if "model" in locals(): del model
            del scores; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
        scores = blend_scores(confirm, [confirm_paths[n] for n in recipe["components"]], recipe["weights"], out / "confirm_scores.npy", deadline)
        predictions = top_predictions(confirm, scores)
        report["confirm_metrics"] = metrics(predictions, confirm.truth)
        report["diagnostics"] = diagnostics(confirm, predictions, out / "confirm_diagnostics.parquet")
        np.savez_compressed(out / "confirm_predictions.npz", user_ids=confirm.users, truth=confirm.catalog.ids[confirm.truth],
                            predictions=confirm.catalog.ids[predictions])
        baseline = (1 / (60 + confirm.ranks.astype(np.float32))).sum(axis=2)
        baseline_pred = top_predictions(confirm, baseline)
        report["confirm_pool_rrf"] = metrics(baseline_pred, confirm.truth)
        report["paired_vs_pool_rrf"] = paired_comparison(predictions, baseline_pred, confirm.truth)
        if bootstrap and (Path(bootstrap) / "old_confirm_predictions.npz").exists() and not config.get("smoke"):
            with np.load(Path(bootstrap) / "old_confirm_predictions.npz") as old:
                if not np.array_equal(old["user_ids"], confirm.users) or not np.array_equal(old["truth"], confirm.catalog.ids[confirm.truth]):
                    raise ValueError("Existing RRF baseline cohort mismatch")
                report["old_rrf_metrics"] = metrics(old["rrf"], old["truth"])
                report["paired_vs_old_rrf"] = paired_comparison(confirm.catalog.ids[predictions], old["rrf"], old["truth"])
        if any(not name.startswith("sasrec") for name in recipe["components"]):
            stages = [Stage(data, out, config, c, bootstrap).fit_sources(deadline).prepare_candidates(deadline)
                      for c in config["train_cutoffs"] + [config["tune_cutoff"]]]
            prepare_training(stages + [confirm], out / "training_final", config, deadline)
            del stages
        del scores, baseline, confirm; gc.collect()
        # Targets up to confirmation+horizon are still observed train labels.
        final = Stage(data, out, config, None, bootstrap, final=True).fit_sources(deadline).prepare_candidates(deadline)
        paths = []
        for name in recipe["components"]:
            d = out / "final" / name; d.mkdir(parents=True, exist_ok=True)
            count = selection["counts"][name]
            reused = reusable_boost(d, name, final, count)
            if reused is not None:
                scores, _ = reused
            elif name.startswith("sasrec"):
                model, _ = train_sequence(name, final, config, device, d, deadline, fixed_epochs=count)
                scores = sequence_scores(final, model, device, d / "scores.npy", deadline=deadline)
            else:
                model, _ = train_boost(name, out / "training_final", final, config, device, d, deadline, fixed_trees=count)
                scores = score_boost(final, model, name, device, d / "scores.npy", deadline=deadline)
            paths.append(d / "scores.npy")
            if "model" in locals(): del model
            del scores; gc.collect()
            if device == "cuda": torch.cuda.empty_cache()
        scores = blend_scores(final, paths, recipe["weights"], out / "final_scores.npy", deadline)
        codes = top_predictions(final, scores)
        submission = pd.DataFrame({"user_id": final.users, "item_id": [" ".join(map(str, row)) for row in final.catalog.ids[codes]]})
        validate_submission(submission, final.sample, final.history)
        test = load_events(Path(data) / "test.csv")
        if not config.get("smoke") and set(final.users) != set(test.user_id.unique()):
            raise ValueError("Submission user set differs from test")
        submission.to_csv(out / "submission.csv", index=False)
        report.update(status=("smoke_completed" if config.get("smoke") else "completed") if not report["failures"] else "completed_with_failures",
                      submission=str(out / "submission.csv"), submission_sha256=sha256(out / "submission.csv"),
                      submission_users=len(submission), full_gpu_training_measured=device == "cuda" and not config.get("smoke"))
    except BaseException:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["rss_mib"] = psutil.Process().memory_info().rss / 2**20
        report["finished_moscow"] = now()
        write_json(out / "summary.json", report)
        print("NIGHT RESULT", json.dumps(report, ensure_ascii=False), flush=True)
    return report
