"""Portable Colab orchestration; this module never mounts Drive or installs packages."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .data import (Catalog, History, load_events, merge_histories, metrics, paired_comparison,
                   sha256, top_indices, validate_submission, write_json)
from .ensemble import contributions
from .retrieval import Source


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if not (destination / member.filename).resolve().is_relative_to(destination):
                raise ValueError("Archive member escapes destination")
        source.extractall(destination)


def load_reference(root, split):
    root = Path(root)
    base = root / "reference" / split
    result = SimpleNamespace(ids=np.load(base / "ids.npy", mmap_mode="r"))
    if split == "final":
        result.users = np.load(base / "users.npy")
        result.truth = None
        result.cpu_predictions = None
    else:
        with np.load(base / "validation_predictions.npz") as saved:
            result.users = saved["user_ids"].copy()
            result.truth = saved["truth"].copy()
            result.cpu_predictions = {name: saved[name].copy() for name in ["als", "rrf", "ranker"]}
    return result


def run_model(root, drive_output, variant, cutoff, config, total_deadline, epochs=None, final=False, python_executable=None):
    """Stream logs and copy complete epoch checkpoints to a private Drive folder."""
    root, drive_output = Path(root), Path(drive_output)
    remaining = total_deadline - time.perf_counter()
    if remaining < 120:
        raise TimeoutError("Total Colab suite budget exhausted")
    cfg = dict(config)
    cfg["budget_seconds"] = min(cfg["budget_seconds"], int(remaining - 60))
    config_path = root / "configs" / f"colab_{variant}_{time.time_ns()}.json"
    write_json(config_path, cfg)
    old = set((root / "artifacts").glob("*_sasrec_*"))
    command = [python_executable or sys.executable, "-u", str(root / "scripts/run_sasrec.py"), "--root", str(root),
               "--config", str(config_path), "--device", "cuda", "--features", variant]
    command += ["--final"] if final else ["--cutoff", str(cutoff)]
    if epochs is not None:
        command += ["--epochs", str(epochs)]
    drive_output.mkdir(parents=True, exist_ok=True)
    log_path = drive_output / f"{variant}_{'final' if final else cutoff}_{time.time_ns()}.log"
    copied = {}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", bufsize=1)
        try:
            for line in process.stdout:
                print(line.rstrip(), flush=True)
                log.write(line)
                log.flush()
                for directory in set((root / "artifacts").glob("*_sasrec_*")) - old:
                    for name in ["best.pt", "training.jsonl"]:
                        path = directory / name
                        if path.exists() and copied.get(str(path)) != path.stat().st_mtime_ns:
                            target = drive_output / directory.name
                            target.mkdir(exist_ok=True)
                            shutil.copy2(path, target / name)
                            copied[str(path)] = path.stat().st_mtime_ns
            code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
    created = set((root / "artifacts").glob("*_sasrec_*")) - old
    if len(created) != 1:
        raise RuntimeError("Cannot identify exactly one new SASRec run")
    directory = created.pop()
    shutil.copytree(directory, drive_output / directory.name, dirs_exist_ok=True)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if code != 0 or summary["status"] != "completed":
        raise RuntimeError(f"SASRec run incomplete; saved diagnostics: {drive_output / directory.name}")
    return directory, summary


def check_alignment(source, reference, catalog, data_hashes, cutoff):
    if not np.array_equal(np.load(source.path / "users.npy"), reference.users):
        raise ValueError("SASRec/CPU user order mismatch")
    if not np.array_equal(np.load(source.path / "catalog.npy"), catalog.ids):
        raise ValueError("SASRec/CPU item mapping mismatch")
    if source.metadata["data_sha256"] != data_hashes or source.metadata["training_cutoff"] != cutoff:
        raise ValueError("SASRec/CPU provenance mismatch")


def blend_predictions(cpu, sequential, weights, k=10):
    size = len(cpu.ids)
    result = np.empty((size, k), dtype=np.int32)
    weight_array = np.array([weights["cpu_rrf"], weights["sasrec"]], dtype=np.float32)
    for row in range(size):
        ids, features = contributions([cpu, sequential], row)
        scores = features @ weight_array
        result[row] = ids[top_indices(scores, ids, k)]
    return result


def tune_blend(cpu, sequential, catalog, baseline_name):
    options = [{"cpu_rrf": 0.0, "sasrec": 1.0}] + [
        {"cpu_rrf": 1.0, "sasrec": weight} for weight in [0.25, 0.5, 1.0, 2.0, 4.0]]
    baseline = cpu.cpu_predictions[baseline_name]
    table = [{"name": "cpu_baseline", "weights": None, **metrics(baseline, cpu.truth)}]
    for weights in options:
        predicted = catalog.ids[blend_predictions(cpu, sequential, weights)]
        table.append({"name": "sasrec_blend", "weights": weights, **metrics(predicted, cpu.truth)})
    best = max(table, key=lambda row: row["ndcg10"])
    return best, table


def confirm_blend(cpu, sequential, catalog, frozen, baseline_name):
    baseline = cpu.cpu_predictions[baseline_name]
    if frozen["weights"] is None:
        return {"accepted": False, "reason": "CPU baseline won on tuning", **metrics(baseline, cpu.truth)}
    predicted = catalog.ids[blend_predictions(cpu, sequential, frozen["weights"])]
    comparison = paired_comparison(predicted, baseline, cpu.truth)
    return {"accepted": comparison["ci95"][0] > 0, "comparison": comparison,
            "baseline": metrics(baseline, cpu.truth), **metrics(predicted, cpu.truth)}


def final_submission(root, drive_output, cpu, sequential, catalog, frozen, accepted, tag):
    root, drive_output = Path(root), Path(drive_output)
    sample = pd.read_csv(root / "sample_submission.csv", dtype={"user_id": "int32", "item_id": str})
    if accepted:
        codes = blend_predictions(cpu, sequential, frozen["weights"])
        result = catalog.ids[codes]
        frame = pd.DataFrame({"user_id": cpu.users, "item_id": [" ".join(map(str, row)) for row in result]})
    else:
        frame = pd.read_csv(root / "reference/final/cpu_submission.csv", dtype={"user_id": "int32", "item_id": str})
    h = History(merge_histories(load_events(root / "train.csv"), load_events(root / "test.csv")), catalog)
    validate_submission(frame, sample, h)
    path = drive_output / f"{tag}_{'sasrec_blend' if accepted else 'cpu_baseline'}.csv"
    if path.exists():
        raise FileExistsError("Never overwrite an existing submission")
    frame.to_csv(path, index=False)
    validate_submission(pd.read_csv(path, dtype={"user_id": "int32", "item_id": str}), sample, h)
    return path
