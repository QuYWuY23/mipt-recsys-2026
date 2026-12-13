from __future__ import annotations

import numpy as np
from pathlib import Path

from .data import metrics, top_indices


def save_ranker(model, path):
    # LightGBM's native Windows file writer cannot open Cyrillic paths.
    Path(path).write_text(model.booster_.model_to_string(), encoding="utf-8")


class FeatureBuilder:
    def __init__(self, history, users, sources, pool):
        self.history, self.sources, self.pool = history, sources, pool
        self.positions = history.positions(users)
        self.names = [f"{name}_{feature}" for name in sources for feature in ["present", "rrank", "score"]]
        self.names += ["rrf_score", "rrf_rrank", "log_popularity", "log_recent_popularity", "item_age",
                       "cold_item", "history_events", "history_unique", "history_span", "user_inactive",
                       "artist_count", "album_count", "artist_recency", "album_recency",
                       "same_last_artist", "same_last_album", "audio_last", "audio_last5", "audio_profile"]

    def build(self, row, candidates, pool_positions):
        h, cat = self.history, self.history.catalog
        features = np.zeros((len(candidates), len(self.names)), dtype=np.float32)
        col = 0
        for source in self.sources.values():
            source_ids = source.ids[row]
            order = np.argsort(source_ids)
            positions = np.searchsorted(source_ids[order], candidates)
            clipped = np.minimum(positions, len(order) - 1)
            found = (positions < len(order)) & (source_ids[order[clipped]] == candidates)
            original_rank = order[clipped]
            features[:, col] = found
            features[found, col + 1] = 1 / (61 + original_rank[found])
            features[:, col + 2] = np.nan
            features[found, col + 2] = source.scores[row, original_rank[found]]
            col += 3
        items, times = h.sequence(self.positions[row])
        length = len(items)
        features[:, col] = self.pool.scores[row, pool_positions]
        features[:, col + 1] = 1 / (61 + pool_positions)
        features[:, col + 2] = np.log1p(h.popularity[candidates])
        features[:, col + 3] = np.log1p(h.recent_popularity[candidates])
        age = np.where(h.item_last_time[candidates] < 0, 1e9, h.now - h.item_last_time[candidates])
        features[:, col + 4] = np.log1p(np.maximum(age, 0))
        features[:, col + 5] = h.popularity[candidates] == 0
        features[:, col + 6] = np.log1p(length)
        features[:, col + 7] = np.log1p(len(np.unique(items)))
        features[:, col + 8] = np.log1p(times[-1] - times[0]) if length else 0
        features[:, col + 9] = np.log1p(h.now - times[-1]) if length else np.log1p(h.now)
        if length:
            for offset, field in enumerate(["artist", "album"]):
                codes = getattr(cat, field)
                keys, counts = np.unique(codes[items], return_counts=True)
                positions = np.searchsorted(keys, codes[candidates])
                clipped = np.minimum(positions, len(keys) - 1)
                found = (positions < len(keys)) & (keys[clipped] == codes[candidates])
                features[found, col + 10 + offset] = np.log1p(counts[clipped[found]])
                last_positions = np.full(len(keys), -1, dtype=np.int32)
                np.maximum.at(last_positions, np.searchsorted(keys, codes[items]), np.arange(length))
                features[found, col + 12 + offset] = 1 / (length - last_positions[clipped[found]])
                features[:, col + 14 + offset] = codes[candidates] == codes[items[-1]]
            audio = cat.audio[items]
            profiles = np.stack([audio[-1], audio[-5:].mean(axis=0), audio.mean(axis=0)])
            profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-12)
            features[:, col + 16:col + 19] = cat.audio[candidates] @ profiles.T
        if np.isinf(features).any():
            raise ValueError("Infinite ranking features")
        return features


def training_examples(builder, truth_codes, cutoff, negatives=64, seed=42):
    """Sample existing candidate negatives; never insert a missing target."""
    rng = np.random.default_rng(seed)
    xs, ys, groups, user_rows = [], [], [], []
    missed = 0
    for row, truth in enumerate(truth_codes):
        pool = builder.pool.ids[row]
        positive = np.flatnonzero(pool == truth)
        if not len(positive):
            missed += 1
            continue  # Zero-positive groups give LambdaRank no training pairs.
        other = np.flatnonzero(pool != truth)
        hard = other[:negatives // 2]
        remaining = other[len(hard):]
        random = rng.choice(remaining, size=min(negatives - len(hard), len(remaining)), replace=False)
        chosen = np.sort(np.r_[positive[0], hard, random])
        xs.append(builder.build(row, pool[chosen], chosen))
        ys.append((pool[chosen] == truth).astype(np.int32))
        groups.append(len(chosen))
        user_rows.append(row)
    if not groups:
        raise ValueError("No positive targets in retrieval candidates")
    return (np.concatenate(xs), np.concatenate(ys), np.array(groups),
            {"cutoff": cutoff, "groups": len(groups), "missed_groups": missed,
             "rows": int(sum(groups)), "negative_sampling": "top half + uniform remaining",
             "artificial_target_insertion": False, "user_rows": user_rows})


def fit_ranker(parts, config, feature_names):
    from lightgbm import LGBMRanker
    model = LGBMRanker(objective="lambdarank", n_estimators=config["ranker"]["iterations"],
                       num_leaves=config["ranker"]["num_leaves"], learning_rate=config["ranker"]["learning_rate"],
                       min_child_samples=100, reg_lambda=5.0, max_bin=127,
                       lambdarank_truncation_level=13, label_gain=[0, 1],
                       n_jobs=config["threads"], random_state=config["seed"],
                       verbosity=-1, deterministic=True, force_col_wise=True)
    x = np.concatenate([part[0] for part in parts])
    y = np.concatenate([part[1] for part in parts])
    groups = np.concatenate([part[2] for part in parts])
    model.fit(x, y, group=groups, feature_name=feature_names)
    return model


def predict_ranker(model, builder, sizes, batch_users=64, deadline=None):
    import time
    predictions = {size: np.empty((len(builder.positions), 10), dtype=np.int32) for size in sizes}
    n = len(builder.positions)
    max_k = max(sizes)
    for start in range(0, n, batch_users):
        if deadline and time.perf_counter() > deadline:
            raise TimeoutError("Run budget exhausted during ranker prediction")
        end = min(start + batch_users, n)
        positions = np.arange(max_k)
        x = np.concatenate([builder.build(row, builder.pool.ids[row, :max_k], positions)
                            for row in range(start, end)])
        scores = model.booster_.predict(x, num_threads=model.get_params()["n_jobs"]).reshape(end - start, max_k)
        for local, row in enumerate(range(start, end)):
            for size in sizes:
                candidates = builder.pool.ids[row, :size]
                keep = top_indices(scores[local, :size], candidates, 10)
                predictions[size][row] = candidates[keep]
        if end % 4096 < batch_users or end == n:
            print(f"Ranker inference {end}/{n}", flush=True)
    return predictions


def evaluate_ranker(predictions, truth_codes):
    return [{"candidate_k": size, **metrics(ids, truth_codes)} for size, ids in predictions.items()]
