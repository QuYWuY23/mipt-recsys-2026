from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .data import metrics, ndcg_per_user, top_indices, write_json


def prune_rows(matrix, k):
    matrix = matrix.tocsr()
    indptr, indices, values = [0], [], []
    for row in range(matrix.shape[0]):
        lo, hi = matrix.indptr[row:row + 2]
        ids, scores = matrix.indices[lo:hi], matrix.data[lo:hi]
        keep = np.flatnonzero(scores > 0)
        if len(keep) > k:
            keep = keep[top_indices(scores[keep], ids[keep], k)]
        keep = keep[np.argsort(ids[keep], kind="stable")]
        indices.extend(ids[keep])
        values.extend(scores[keep])
        indptr.append(len(indices))
    return sparse.csr_matrix((np.asarray(values, dtype=np.float32),
                              np.asarray(indices, dtype=np.int32), np.asarray(indptr)), shape=matrix.shape)


def fit_knn_graphs(x, exponents, neighbors, block_size=256, progress=print):
    """Blockwise co-occurrence, never materializing the full item-item matrix."""
    n = x.shape[1]
    popularity = np.asarray(x.sum(axis=0)).ravel()
    xc = x.tocsc()
    blocks = {exponent: [] for exponent in exponents}
    started = time.perf_counter()
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        cross = (xc[:, start:stop].T @ x).tocsr()
        row_ids = np.repeat(np.arange(stop - start), np.diff(cross.indptr))
        cross.data[cross.indices == row_ids + start] = 0
        cross.eliminate_zeros()
        row_ids = np.repeat(np.arange(stop - start), np.diff(cross.indptr))
        for exponent in exponents:
            normalized = cross.copy()
            denominator = (np.maximum(popularity[start:stop][row_ids], 1) *
                           np.maximum(popularity[cross.indices], 1)) ** exponent
            normalized.data /= denominator
            blocks[exponent].append(prune_rows(normalized, neighbors))
        if start == 0 or stop == n or (start // block_size) % 20 == 0:
            progress(f"KNN {stop}/{n}, {time.perf_counter() - started:.1f}s", flush=True)
    return {exponent: sparse.vstack(parts, format="csr") for exponent, parts in blocks.items()}


def fit_transitions(history, smoothing=5.0):
    users = history.events.user_id.to_numpy()
    items = history.items
    valid = (users[:-1] == users[1:]) & (items[:-1] != items[1:])
    matrix = sparse.csr_matrix((np.ones(int(valid.sum()), dtype=np.float32),
                                (items[:-1][valid], items[1:][valid])),
                               shape=(len(history.catalog.ids),) * 2)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    matrix.data /= np.repeat(totals + smoothing, np.diff(matrix.indptr))
    return prune_rows(matrix, 256)


class Retrieval:
    def __init__(self, history, config):
        self.history = history
        self.config = config

    def fit(self, exponents=None):
        from implicit.cpu.als import AlternatingLeastSquares
        h, cfg = self.history, self.config
        self.active_items = np.flatnonzero(h.popularity > 0)
        self.als = AlternatingLeastSquares(**cfg["als"], num_threads=cfg["threads"],
                                          random_state=cfg["seed"], dtype=np.float32)
        started = time.perf_counter()
        with threadpool_limits(limits=cfg["threads"]):
            self.als.fit(h.x[:, self.active_items].tocsr(), show_progress=False)
        print(f"ALS fit {time.perf_counter() - started:.1f}s", flush=True)
        self.item_factors = np.zeros((len(h.catalog.ids), cfg["als"]["factors"]), dtype=np.float32)
        self.item_factors[self.active_items] = self.als.item_factors
        self.graphs = fit_knn_graphs(h.x, exponents or cfg["knn_exponents"], cfg["graph_neighbors"],
                                     cfg["graph_block_size"])
        self.transitions = fit_transitions(h)
        n = len(h.catalog.ids)
        self.metadata_graphs = {}
        for name in ["artist", "album"]:
            codes = getattr(h.catalog, name)
            # Each metadata row distributes mass over its tracks, favoring observed tracks.
            mass = np.sqrt(h.popularity + 1)
            totals = np.bincount(codes, weights=mass)
            self.metadata_graphs[name] = sparse.csr_matrix(
                (mass / totals[codes], (codes, np.arange(n))), shape=(int(codes.max()) + 1, n))
        return self

    def source_names(self):
        cfg = self.config
        return (["als", "popularity", "recent_popularity"] +
                [f"knn_{exponent:g}_{length}" for exponent in self.graphs for length in cfg["context_lengths"]] +
                ["transition_1", "transition_5", "artist", "album", "audio"])

    def score(self, name, users):
        h = self.history
        positions = h.positions(users)
        n = len(h.catalog.ids)
        if name in ("popularity", "recent_popularity"):
            vector = h.popularity if name == "popularity" else h.recent_popularity
            scores = np.broadcast_to(vector, (len(users), n)).copy()
        elif name == "als":
            scores = np.broadcast_to(h.popularity, (len(users), n)).copy()
            known = positions >= 0
            scores[known] = self.als.user_factors[positions[known]] @ self.item_factors.T
            scores[:, h.popularity == 0] = -1e20
        elif name.startswith("knn_"):
            _, exponent, length = name.split("_")
            scores = (h.context(users, int(length)) @ self.graphs[float(exponent)]).toarray()
        elif name.startswith("transition_"):
            length = int(name.split("_")[1])
            scores = (h.context(users, length) @ self.transitions).toarray()
        elif name in ("artist", "album"):
            context = h.context(users, 20)
            codes = getattr(h.catalog, name)
            mapping = sparse.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), codes)),
                                         shape=(n, int(codes.max()) + 1))
            scores = ((context @ mapping) @ self.metadata_graphs[name]).toarray()
        elif name == "audio":
            context = h.context(users, 20)
            profile = context @ h.catalog.audio
            profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-12)
            scores = profile @ h.catalog.audio.T
        else:
            raise ValueError(f"Unknown source {name}")
        scores = np.asarray(scores, dtype=np.float32)
        if name != "als":
            # Popularity is a deterministic fallback for zero-evidence rows/items.
            scores += (1e-8 * h.popularity / max(float(h.popularity.max()), 1))[None, :]
        h.mask_seen(scores, positions)
        if np.isnan(scores).any():
            raise ValueError(f"Non-finite {name} scores")
        return scores

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(exist_ok=True)
        h = self.history
        np.savez_compressed(directory / "als.npz", user_ids=h.users, item_ids=h.catalog.ids,
                            active_items=self.active_items, user_factors=self.als.user_factors,
                            item_factors=self.item_factors)
        for exponent, graph in self.graphs.items():
            sparse.save_npz(directory / f"knn_{exponent:g}.npz", graph)
        sparse.save_npz(directory / "transitions.npz", self.transitions)
        sparse.save_npz(directory / "binary_history.npz", h.x)
        h.events.to_parquet(directory / "events.parquet", index=False)


class Source:
    def __init__(self, directory):
        self.path = Path(directory)
        self.ids = np.load(self.path / "ids.npy", mmap_mode="r")
        self.scores = np.load(self.path / "scores.npy", mmap_mode="r")
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))


def generate_source(model, name, users, directory, truth=None, deadline=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    cfg, cat = model.config, model.history.catalog
    depth = min(cfg["retrieval_depth"], len(cat.ids) - max(np.diff(model.history.x.indptr)))
    if depth < 10:
        raise ValueError("Catalog too small for ten unseen recommendations")
    ids = np.lib.format.open_memmap(directory / "ids.npy", mode="w+", dtype=np.int32, shape=(len(users), depth))
    values = np.lib.format.open_memmap(directory / "scores.npy", mode="w+", dtype=np.float32, shape=ids.shape)
    started = time.perf_counter()
    with threadpool_limits(limits=cfg["threads"]):
        for start in range(0, len(users), cfg["batch_size"]):
            if deadline and time.perf_counter() > deadline:
                raise TimeoutError("Run budget exhausted during retrieval")
            batch = users[start:start + cfg["batch_size"]]
            scores = model.score(name, batch)
            for local in range(len(batch)):
                chosen = top_indices(scores[local], cat.ids, depth)
                ids[start + local] = chosen
                values[start + local] = scores[local, chosen]
    ids.flush()
    values.flush()
    info = {"name": name, "users": len(users), "depth": depth, "seconds": time.perf_counter() - started,
            "max_history_timestamp": model.history.now, "item_codes": "sorted catalog item_id, zero based"}
    if truth is not None:
        predicted_ids = cat.ids[ids[:, :10]]
        info.update(metrics(predicted_ids, truth))
        truth_codes = cat.encode(truth)
        info["recall"] = {str(k): float((ids[:, :k] == truth_codes[:, None]).any(axis=1).mean())
                          for k in [10, 200, 500, 1000] if k <= depth}
        np.save(directory / "ndcg.npy", ndcg_per_user(predicted_ids, truth))
    write_json(directory / "metadata.json", info)
    print(f"SOURCE {name}: {json.dumps(info)}", flush=True)
    return Source(directory)
