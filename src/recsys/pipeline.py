from __future__ import annotations

import gc
import json
import platform
import sys
import time
import traceback
import zipfile
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from .data import (INPUTS, PREPARATION_VERSION, Catalog, History, load_events, merge_histories,
                   metrics, ndcg_per_user, paired_comparison, sha256, temporal_split,
                   validate_submission, write_json)
from .ensemble import candidate_report, fuse_sources, select_sources, tune_weights
from .external import load_external_source
from .ranking import FeatureBuilder, evaluate_ranker, fit_ranker, predict_ranker, save_ranker, training_examples
from .retrieval import Retrieval, Source, generate_source


def all_source_names(cfg):
    return (["als", "popularity", "recent_popularity"] +
            [f"knn_{e:g}_{k}" for e in cfg["knn_exponents"] for k in cfg["context_lengths"]] +
            ["transition_1", "transition_5", "artist", "album", "audio"] + list(cfg.get("extra_sources", {})))


def stage(events, catalog, cfg, directory, cutoff, source_names=None, deadline=None, users=None):
    directory.mkdir(exist_ok=True)
    if cutoff is not None:
        history_events, targets = temporal_split(events, cutoff, cfg["horizon"], cfg["min_history"])
        users, truth = targets.user_id.to_numpy(), targets.item_id.to_numpy()
        targets.to_parquet(directory / "targets.parquet", index=False)
    else:
        history_events, truth = events, None
    history = History(history_events, catalog)
    np.save(directory / "users.npy", users)
    names = source_names or all_source_names(cfg)
    sources = {}
    missing = []
    for name in names:
        if name in cfg.get("extra_sources", {}):
            path = Path(cfg["extra_sources"][name][str(cutoff) if cutoff is not None else "final"])
            provenance = json.loads((directory.parent / "provenance.json").read_text(encoding="utf-8"))
            sources[name] = load_external_source(path, users, catalog.ids, history.now, cutoff,
                {key: value["sha256"] for key, value in provenance["data"].items()}, cfg["retrieval_depth"])
            for row, position in enumerate(history.positions(users)):
                if position >= 0 and np.isin(sources[name].ids[row], history.x[position].indices).any():
                    raise ValueError("External source contains seen items")
            continue
        source_dir = directory / name
        if (source_dir / "metadata.json").is_file():
            sources[name] = Source(source_dir)
        else:
            missing.append(name)
    if missing:
        exponents = sorted({float(name.split("_")[1]) for name in names if name.startswith("knn_")})
        model = Retrieval(history, cfg).fit(exponents=exponents)
        for name in missing:
            # A failed partial source is retained under a unique diagnostic name.
            partial = directory / name
            if partial.exists():
                partial.rename(directory / f"{name}_partial_{time.time_ns()}")
            sources[name] = generate_source(model, name, users, directory / name, truth, deadline)
        if cutoff is None:
            model.save(directory / "model")
        del model
        gc.collect()
    sources = {name: sources[name] for name in names}
    write_json(directory / "split.json", {"cutoff": cutoff, "horizon": cfg["horizon"],
               "history_events": len(history.events), "history_users": len(history.users),
               "evaluation_users": len(users), "max_history_timestamp": history.now,
               "cold_target_fraction": float((history.popularity[catalog.encode(truth)] == 0).mean())
               if truth is not None else None,
               "test_history_used_for_validation": False,
               "target": "first unseen item, cutoff < timestamp <= cutoff+horizon; >=2 history events"})
    return history, users, truth, sources


def make_pool(sources, weights, directory, cfg, deadline):
    if (directory / "metadata.json").is_file():
        return Source(directory)
    if directory.exists():
        directory.rename(directory.with_name(directory.name + f"_partial_{time.time_ns()}"))
    return fuse_sources(sources, weights, directory, cfg["retrieval_depth"], deadline)


def diagnostics(history, users, truth, predictions):
    positions = history.positions(users)
    truth_codes = history.catalog.encode(truth)
    frame = pd.DataFrame({"user_id": users, "target_item_id": truth,
                          "history_items": np.diff(history.x.indptr)[positions],
                          "target_train_users": history.popularity[truth_codes]})
    frame["history_group"] = pd.cut(frame.history_items, [0, 10, 30, 100, np.inf]).astype(str)
    frame["target_pop_group"] = pd.cut(frame.target_train_users, [-1, 0, 10, 100, 1000, np.inf]).astype(str)
    for name, ids in predictions.items():
        frame[f"{name}_ndcg"] = ndcg_per_user(ids, truth)
    result = {}
    for key in ["history_group", "target_pop_group"]:
        result[key] = frame.groupby(key, observed=True).agg(
            users=("user_id", "size"), **{name: (f"{name}_ndcg", "mean") for name in predictions}).reset_index().to_dict("records")
    return frame, result


def execute(root, config_path, resume=None):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    start = time.perf_counter()
    deadline = start + cfg["budget_seconds"]
    run_id = resume or datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d_%H%M%S_%f") + "_cpu_ensemble"
    out = root / "artifacts" / run_id
    out.mkdir(parents=True, exist_ok=bool(resume))
    prior_elapsed = 0.0
    if resume and (out / "summary.json").exists():
        prior = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        prior_elapsed = prior.get("total_elapsed_seconds_all_invocations", prior.get("elapsed_seconds_this_invocation", 0.0))
        deadline -= prior_elapsed
    report = {"run_id": run_id, "date_moscow": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(),
              "status": "running", "hypothesis": "Recency, item co-occurrence and transitions complement ALS; temporal OOF ranking improves NDCG@10",
              "config": cfg, "preparation_version": PREPARATION_VERSION,
              "kaggle_public_score": None, "kaggle_private_score": None, "kaggle_submitted": False,
              "rules_verified_online": False}
    try:
        inputs = {name: {"sha256": sha256(root / name), "bytes": (root / name).stat().st_size} for name in INPUTS}
        if resume:
            previous = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
            if previous["data"] != inputs or previous["config"] != cfg:
                raise ValueError("Cannot resume with different data/config")
        report["data"] = inputs
        write_json(out / "provenance.json", {"data": inputs, "config": cfg})
        with zipfile.ZipFile(out / f"code_snapshot_{time.time_ns()}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for folder in ["src", "scripts", "configs", "tests"]:
                for path in (root / folder).rglob("*"):
                    if path.is_file() and path.suffix in [".py", ".json"]:
                        z.write(path, path.relative_to(root))
        report["code_sha256"] = {str(p.relative_to(root)): sha256(p) for p in (root / "src").rglob("*.py")}
        report["resources"] = {"cpu_logical": psutil.cpu_count(), "threads": cfg["threads"],
            "ram_total_gib": psutil.virtual_memory().total / 2**30,
            "ram_available_gib_at_start": psutil.virtual_memory().available / 2**30,
            "python": platform.python_version(), "versions": {p: version(p) for p in ["numpy", "scipy", "pandas", "implicit", "lightgbm", "torch"]}}
        train = load_events(root / "train.csv")
        test = load_events(root / "test.csv")
        for name, mapping in cfg.get("extra_sources", {}).items():
            import re
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name in all_source_names({**cfg, "extra_sources": {}}):
                raise ValueError("External source name must be a unique identifier")
            expected = {str(c) for c in cfg["ranker_train_cutoffs"] + [cfg["tune_cutoff"], cfg["confirm_cutoff"]]} | {"final"}
            if not expected.issubset(mapping):
                raise ValueError(f"External source {name} requires separate sources at {sorted(expected)}")
        catalog = Catalog(root / "item_features.parquet")
        np.savez_compressed(out / "catalog.npz", item_ids=catalog.ids, artist=catalog.artist,
                            album=catalog.album, artist_values=catalog.artist_values, album_values=catalog.album_values)
        # Label windows for ranker training must end before its validation cutoff.
        if max(cfg["ranker_train_cutoffs"]) + cfg["horizon"] > cfg["tune_cutoff"]:
            raise ValueError("OOF label window overlaps tuning history")
        if cfg["tune_cutoff"] + cfg["horizon"] > cfg["confirm_cutoff"]:
            raise ValueError("Tuning targets extend beyond confirmation cutoff")
        print(f"RUN {run_id}; tune retrieval", flush=True)
        tune_dir = out / "tune"
        tune_h, tune_u, tune_y, tune_sources = stage(train, catalog, cfg, tune_dir, cfg["tune_cutoff"], deadline=deadline)
        names = select_sources(tune_sources)
        selected_sources = {name: tune_sources[name] for name in names}
        if (out / "ensemble_selection.json").is_file():
            selection = json.loads((out / "ensemble_selection.json").read_text(encoding="utf-8"))
            weights = selection["weights"]
        else:
            weights, candidates = tune_weights(tune_sources, names, catalog.encode(tune_y), deadline)
            selection = {"names": names, "weights": weights, "candidates": candidates,
                         "selection_cutoff": cfg["tune_cutoff"], "confirmation_used": False}
            write_json(out / "ensemble_selection.json", selection)
        print("FROZEN RRF", weights, flush=True)
        tune_pool = make_pool(selected_sources, weights, tune_dir / "rrf", cfg, deadline)
        write_json(tune_dir / "candidate_report.json", candidate_report(selected_sources, tune_pool, catalog.encode(tune_y)))
        tune_builder = FeatureBuilder(tune_h, tune_u, selected_sources, tune_pool)
        train_parts, training_report = [], []
        for cutoff in cfg["ranker_train_cutoffs"]:
            print(f"OOF ranking examples at {cutoff}", flush=True)
            directory = out / f"oof_{cutoff}"
            h, u, y, sources = stage(train, catalog, cfg, directory, cutoff, names, deadline)
            pool = make_pool(sources, weights, directory / "rrf", cfg, deadline)
            builder = FeatureBuilder(h, u, sources, pool)
            x, labels, groups, info = training_examples(builder, catalog.encode(y), cutoff,
                cfg["ranker"]["train_negatives"], cfg["seed"])
            train_parts.append((x, labels, groups))
            training_report.append(info)
            del h, builder, sources, pool
            gc.collect()
        print("Fit ranker on earlier OOF examples", flush=True)
        with threadpool_limits(limits=cfg["threads"]):
            ranker = fit_ranker(train_parts, cfg, tune_builder.names)
            save_ranker(ranker, out / "ranker_tune.txt")
            tune_ranked = predict_ranker(ranker, tune_builder, cfg["ranker"]["candidate_sizes"], deadline=deadline)
        tuning_table = evaluate_ranker(tune_ranked, catalog.encode(tune_y))
        ranker_k = max(tuning_table, key=lambda row: row["ndcg10"])["candidate_k"]
        write_json(out / "ranker_selection.json", {"candidate_k": ranker_k, "results": tuning_table,
            "selection_cutoff": cfg["tune_cutoff"], "confirmation_used": False, "feature_names": tune_builder.names})
        x, labels, groups, info = training_examples(tune_builder, catalog.encode(tune_y), cfg["tune_cutoff"],
                                                  cfg["ranker"]["train_negatives"], cfg["seed"])
        train_parts.append((x, labels, groups))
        training_report.append(info)
        print("Refit ranker including tuning window; confirmation remains untouched", flush=True)
        with threadpool_limits(limits=cfg["threads"]):
            ranker = fit_ranker(train_parts, cfg, tune_builder.names)
        save_ranker(ranker, out / "ranker_confirm.txt")
        feature_names = tune_builder.names
        tune_predictions = {"als": catalog.ids[tune_sources["als"].ids[:, :10]],
                            "rrf": catalog.ids[tune_pool.ids[:, :10]], "ranker": catalog.ids[tune_ranked[ranker_k]]}
        tune_metrics = {name: metrics(pred, tune_y) for name, pred in tune_predictions.items()}
        frame, diag = diagnostics(tune_h, tune_u, tune_y, tune_predictions)
        frame.to_parquet(tune_dir / "diagnostics.parquet", index=False)
        write_json(tune_dir / "diagnostics.json", diag)
        np.savez_compressed(tune_dir / "validation_predictions.npz", user_ids=tune_u, truth=tune_y, **tune_predictions)
        del tune_sources, selected_sources, tune_builder, tune_h, tune_pool, tune_ranked
        gc.collect()
        print("Frozen-model confirmation", flush=True)
        confirm_dir = out / "confirm"
        h, u, y, sources = stage(train, catalog, cfg, confirm_dir, cfg["confirm_cutoff"], names, deadline)
        pool = make_pool(sources, weights, confirm_dir / "rrf", cfg, deadline)
        write_json(confirm_dir / "candidate_report.json", candidate_report(sources, pool, catalog.encode(y)))
        builder = FeatureBuilder(h, u, sources, pool)
        with threadpool_limits(limits=cfg["threads"]):
            ranked = predict_ranker(ranker, builder, [ranker_k], deadline=deadline)[ranker_k]
        predictions = {"als": catalog.ids[sources["als"].ids[:, :10]],
                       "rrf": catalog.ids[pool.ids[:, :10]], "ranker": catalog.ids[ranked]}
        confirm_metrics = {name: metrics(pred, y) for name, pred in predictions.items()}
        comparisons = {name: paired_comparison(predictions[name], predictions["als"], y) for name in ["rrf", "ranker"]}
        eligible = [name for name in ["rrf", "ranker"] if comparisons[name]["ci95"][0] > 0 and
                    tune_metrics[name]["ndcg10"] > tune_metrics["als"]["ndcg10"]]
        winner = max(eligible, key=lambda name: confirm_metrics[name]["ndcg10"]) if eligible else "als"
        if winner == "ranker" and "rrf" in eligible:
            against_rrf = paired_comparison(predictions["ranker"], predictions["rrf"], y)
            if against_rrf["ci95"][0] <= 0 or tune_metrics["ranker"]["ndcg10"] <= tune_metrics["rrf"]["ndcg10"]:
                winner = "rrf"
            comparisons["ranker_minus_rrf"] = against_rrf
        report.update(tune_metrics=tune_metrics, confirm_metrics=confirm_metrics,
                      comparisons=comparisons, selected_model=winner, ensemble_weights=weights,
                      source_names=names, ranker_k=ranker_k)
        print("VALIDATION", json.dumps({key: report[key] for key in ["tune_metrics", "confirm_metrics", "comparisons", "selected_model"]}), flush=True)
        np.savez_compressed(confirm_dir / "validation_predictions.npz", user_ids=u, truth=y, **predictions)
        frame, diag = diagnostics(h, u, y, predictions)
        frame.to_parquet(confirm_dir / "diagnostics.parquet", index=False)
        write_json(confirm_dir / "diagnostics.json", diag)
        # Independently compare cohort and exact ALS with the preserved notebook run.
        previous = root / "artifacts/20261203_210647_474026_ffm/validation_predictions.npz"
        if previous.is_file():
            with np.load(previous) as old:
                parity = {"same_users": bool(np.array_equal(u, old["user_ids"])),
                          "same_targets": bool(np.array_equal(y, old["truth"])),
                          "same_als_predictions": bool(np.array_equal(predictions["als"], old["als"]))}
            report["baseline_parity"] = parity
            if not all(parity.values()):
                raise AssertionError(f"Existing ALS baseline/cohort changed: {parity}")
        if winner == "ranker":
            x, labels, groups, info = training_examples(builder, catalog.encode(y), cfg["confirm_cutoff"],
                cfg["ranker"]["train_negatives"], cfg["seed"])
            train_parts.append((x, labels, groups))
            training_report.append(info)
            with threadpool_limits(limits=cfg["threads"]):
                ranker = fit_ranker(train_parts, cfg, feature_names)
        save_ranker(ranker, out / "ranker_final.txt")
        write_json(out / "ranker_training.json", training_report)
        del train_parts, x, labels, groups, builder, h, sources, pool, ranked
        gc.collect()
        print("Final training on provided train/test histories", flush=True)
        merged = merge_histories(train, test)
        report["final_history"] = {"events": len(merged), "overlap_handling": "max per-file event multiplicity; test ordering authoritative on ties"}
        sample = pd.read_csv(root / "sample_submission.csv", dtype={"user_id": "int32", "item_id": str})
        if not sample.user_id.is_unique or set(sample.user_id) != set(test.user_id):
            raise ValueError("Sample users must match test users exactly")
        final_names = names if winner != "als" else ["als"]
        final_h, requested, _, final_sources = stage(merged, catalog, cfg, out / "final", None, final_names,
                                                   deadline, sample.user_id.to_numpy())
        if winner == "als":
            result = catalog.ids[final_sources["als"].ids[:, :10]]
        else:
            final_pool = make_pool(final_sources, weights, out / "final/rrf", cfg, deadline)
            if winner == "rrf":
                result = catalog.ids[final_pool.ids[:, :10]]
            else:
                final_builder = FeatureBuilder(final_h, requested, final_sources, final_pool)
                with threadpool_limits(limits=cfg["threads"]):
                    result = catalog.ids[predict_ranker(ranker, final_builder, [ranker_k], deadline=deadline)[ranker_k]]
        submission = pd.DataFrame({"user_id": requested, "item_id": [" ".join(map(str, row)) for row in result]})
        validate_submission(submission, sample, final_h)
        (root / "submissions").mkdir(exist_ok=True)
        path = root / "submissions" / f"{run_id}_{winner}.csv"
        if path.exists():
            raise FileExistsError(f"Never overwrite an existing submission: {path}")
        submission.to_csv(path, index=False)
        reloaded = pd.read_csv(path, dtype={"user_id": "int32", "item_id": str})
        validate_submission(reloaded, sample, final_h)
        np.savez_compressed(out / "final_predictions.npz", user_ids=requested, predictions=result)
        report.update(submission=str(path.relative_to(root)), submission_sha256=sha256(path),
                      status="completed", sasrec={"status": "not_run_no_gpu", "full_training_measured": False})
        # Verify original data has not changed and independently filter raw histories.
        assert all(sha256(root / name) == inputs[name]["sha256"] for name in INPUTS)
        seen_pairs = pd.MultiIndex.from_frame(pd.concat([train, test])[["user_id", "item_id"]])
        output_pairs = pd.MultiIndex.from_arrays([np.repeat(requested, 10), result.ravel()])
        assert not output_pairs.isin(seen_pairs).any()
        write_json(out / "independent_verification.json", {"submission": "passed", "raw_seen_filter": "passed",
                   "input_sha256": "unchanged", "baseline_parity": report.get("baseline_parity")})
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=traceback.format_exc())
        raise
    finally:
        report["elapsed_seconds_this_invocation"] = time.perf_counter() - start
        report["total_elapsed_seconds_all_invocations"] = prior_elapsed + report["elapsed_seconds_this_invocation"]
        memory = psutil.Process().memory_info()
        report["process_peak_working_set_mib"] = getattr(memory, "peak_wset", memory.rss) / 2**20
        write_json(out / "summary.json", report)
        (root / "experiments").mkdir(exist_ok=True)
        with (root / "experiments/registry.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, ensure_ascii=False) + "\n")
    return report, out


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/cpu_ensemble.json"))
    parser.add_argument("--resume", help="Resume cached retrieval from an incomplete run ID")
    args = parser.parse_args()
    root = args.root.resolve()
    log_dir = root / "artifacts"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / (datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d_%H%M%S") + "_cpu_execution.log")
    stdout, stderr = sys.stdout, sys.stderr
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            report, out = execute(root, args.config.resolve(), args.resume)
            write_json(out / "execution_log.json", {"path": str(log_path.relative_to(root))})
            print(f"COMPLETED {out}; selected={report['selected_model']}; submission={report['submission']}", flush=True)
        finally:
            sys.stdout, sys.stderr = stdout, stderr

