from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import metrics, top_indices, write_json
from .retrieval import Source


def select_sources(sources):
    best = lambda names: max(names, key=lambda n: sources[n].metadata["ndcg10"])
    knn = best([name for name in sources if name.startswith("knn_")])
    transition = best([name for name in sources if name.startswith("transition_")])
    names = ["als", knn, transition, "artist", "album", "audio", "recent_popularity"]
    extras = [name for name in sources if name not in names and name != "popularity"
              and not name.startswith(("knn_", "transition_"))]
    return names + extras


def weight_grid(names):
    als, knn, transition, *_ = names
    result = {f"single_{name}": {name: 1.0} for name in names}
    for a in [0.5, 1.0, 2.0]:
        for t in [0.25, 0.5, 1.0]:
            result[f"core_a{a:g}_t{t:g}"] = {als: a, knn: 1.0, transition: t}
    for scale in [0.25, 0.5, 1.0]:
        result[f"hybrid_{scale:g}"] = {**{n: scale for n in names[3:]}, als: 1, knn: 1, transition: 0.5}
    return result


def contributions(sources, row):
    lists = [np.asarray(source.ids[row]) for source in sources]
    unique, inverse = np.unique(np.concatenate(lists), return_inverse=True)
    features = np.zeros((len(unique), len(sources)), dtype=np.float32)
    offset = 0
    for col, ids in enumerate(lists):
        features[inverse[offset:offset + len(ids)], col] = 1 / (60 + np.arange(1, len(ids) + 1))
        offset += len(ids)
    return unique, features


def tune_weights(sources, names, truth_codes, deadline=None):
    configs = weight_grid(names)
    labels = list(configs)
    weights = np.array([[configs[label].get(name, 0) for label in labels] for name in names], dtype=np.float32)
    predictions = np.empty((len(labels), len(truth_codes), 10), dtype=np.int32)
    selected_sources = [sources[name] for name in names]
    started = time.perf_counter()
    for row in range(len(truth_codes)):
        if row % 1000 == 0:
            if deadline and time.perf_counter() > deadline:
                raise TimeoutError("Run budget exhausted during ensemble tuning")
            if row:
                print(f"RRF tuning {row}/{len(truth_codes)}, {time.perf_counter() - started:.1f}s", flush=True)
        ids, features = contributions(selected_sources, row)
        scores = features @ weights
        for col in range(len(labels)):
            predictions[col, row] = ids[top_indices(scores[:, col], ids, 10)]
    table = [{"name": label, "weights": configs[label], **metrics(predictions[i], truth_codes)}
             for i, label in enumerate(labels)]
    # Prefer fewer components on an exact metric tie.
    best = max(table, key=lambda x: (x["ndcg10"], -len(x["weights"])))
    return best["weights"], table


def fuse_sources(sources, weights, directory, depth=1000, deadline=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    names = [name for name, weight in weights.items() if weight > 0]
    selected = [sources[name] for name in names]
    size = len(selected[0].ids)
    depth = min(depth, min(source.ids.shape[1] for source in selected))
    ids_out = np.lib.format.open_memmap(directory / "ids.npy", mode="w+", dtype=np.int32, shape=(size, depth))
    scores_out = np.lib.format.open_memmap(directory / "scores.npy", mode="w+", dtype=np.float32, shape=(size, depth))
    weights_array = np.array([weights[name] for name in names], dtype=np.float32)
    for row in range(size):
        if row % 1000 == 0 and deadline and time.perf_counter() > deadline:
            raise TimeoutError("Run budget exhausted during RRF inference")
        ids, features = contributions(selected, row)
        scores = features @ weights_array
        keep = top_indices(scores, ids, depth)
        ids_out[row], scores_out[row] = ids[keep], scores[keep]
    ids_out.flush()
    scores_out.flush()
    write_json(directory / "metadata.json", {"name": "rrf", "weights": weights, "depth": depth, "users": size})
    return Source(directory)


def candidate_report(sources, pool, truth_codes):
    result = {"rrf_recall": {}, "union_recall": {}, "source_unique_recall": {}}
    hits = np.stack([(source.ids == truth_codes[:, None]).any(axis=1) for source in sources.values()])
    for k in [200, 500, 1000]:
        if k <= pool.ids.shape[1]:
            result["rrf_recall"][str(k)] = float((pool.ids[:, :k] == truth_codes[:, None]).any(axis=1).mean())
            hit_at_k = np.stack([(source.ids[:, :k] == truth_codes[:, None]).any(axis=1)
                                 for source in sources.values()])
            result["union_recall"][str(k)] = float(hit_at_k.any(axis=0).mean())
    for col, name in enumerate(sources):
        result["source_unique_recall"][name] = float((hits[col] & (hits.sum(axis=0) == 1)).mean())
    return result
