from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

EVENT_COLUMNS = ["user_id", "item_id", "timestamp"]
INPUTS = ["train.csv", "test.csv", "item_features.parquet", "sample_submission.csv"]
PREPARATION_VERSION = "stable_events_binary_csr_v2_multiset_merge"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   default=lambda v: v.item() if isinstance(v, np.generic) else str(v)),
                          encoding="utf-8")


def load_events(path):
    frame = pd.read_csv(path, dtype={"user_id": "int32", "item_id": "int32", "timestamp": "int64"})
    if list(frame.columns) != EVENT_COLUMNS or frame.isna().any().any():
        raise ValueError(f"Invalid events: {path}")
    frame["_row"] = np.arange(len(frame), dtype=np.int64)
    return frame


def temporal_split(events, cutoff, horizon, min_history=2):
    history = events.loc[events.timestamp <= cutoff].copy()
    future = events.loc[(events.timestamp > cutoff) & (events.timestamp <= cutoff + horizon)].copy()
    seen = pd.MultiIndex.from_frame(history[["user_id", "item_id"]])
    future = future.loc[~pd.MultiIndex.from_frame(future[["user_id", "item_id"]]).isin(seen)]
    eligible = history.groupby("user_id", sort=False).size()
    future = future[future.user_id.isin(eligible[eligible >= min_history].index)]
    targets = (future.sort_values(["timestamp", "_row"], kind="stable")
               .drop_duplicates("user_id", keep="first")
               .sort_values("user_id", kind="stable").reset_index(drop=True))
    return history, targets


def merge_histories(train, test):
    """Use test as authoritative history for its users, supplement absent train events.

    Match copies by (user,item,time,occurrence). Preserve max multiplicity, rather
    than erasing genuine within-file repetitions. At equal times test order wins;
    unmatched train events follow in train order. Cross-file order is unknowable.
    """
    train = train.copy()
    test = test.copy()
    train["_occ"] = train.groupby(EVENT_COLUMNS, sort=False).cumcount()
    test["_occ"] = test.groupby(EVENT_COLUMNS, sort=False).cumcount()
    keys = EVENT_COLUMNS + ["_occ"]
    in_test = pd.MultiIndex.from_frame(train[keys]).isin(pd.MultiIndex.from_frame(test[keys]))
    extra = train.loc[~in_test].copy()
    test["_source"] = 0
    extra["_source"] = 1
    result = pd.concat([test, extra], ignore_index=True)
    result = result.sort_values(["user_id", "timestamp", "_source", "_row"], kind="stable")
    result = result[EVENT_COLUMNS].reset_index(drop=True)
    result["_row"] = np.arange(len(result), dtype=np.int64)
    return result


def ndcg_per_user(predictions, truth):
    predictions = np.asarray(predictions)
    return ((predictions == np.asarray(truth)[:, None]) /
            np.log2(np.arange(predictions.shape[1]) + 2)).sum(axis=1)


def metrics(predictions, truth):
    values = ndcg_per_user(predictions[:, :10], truth)
    return {"ndcg10": float(values.mean()), "hitrate10": float((values > 0).mean()),
            "users": len(values)}


def paired_comparison(predictions, baseline, truth):
    delta = ndcg_per_user(predictions, truth) - ndcg_per_user(baseline, truth)
    se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else 0.0
    return {"mean_delta": float(delta.mean()),
            "ci95": [float(delta.mean() - 1.96 * se), float(delta.mean() + 1.96 * se)]}


def top_indices(scores, item_ids, k):
    """Exact top-k, descending score and ascending original item ID on ties."""
    valid = np.flatnonzero(np.isfinite(scores))
    if len(valid) < k:
        raise ValueError(f"Only {len(valid)} eligible items; need {k}")
    values = scores[valid]
    boundary = np.partition(values, len(values) - k)[len(values) - k]
    above = valid[values > boundary]
    equal = valid[values == boundary]
    equal = equal[np.argsort(item_ids[equal], kind="stable")]
    selected = np.concatenate([above, equal[:k - len(above)]])
    return selected[np.lexsort((item_ids[selected], -scores[selected]))]


class Catalog:
    def __init__(self, path):
        features = pd.read_parquet(path).sort_values("item_id", kind="stable")
        if features.item_id.duplicated().any() or features.isna().any().any():
            raise ValueError("Invalid catalog metadata")
        self.ids = features.item_id.to_numpy(dtype=np.int32)
        self.artist_values, self.artist = np.unique(features.artist_id, return_inverse=True)
        self.album_values, self.album = np.unique(features.album_id, return_inverse=True)
        audio = np.stack(features.embeddings).astype(np.float32)
        if audio.ndim != 2 or not np.isfinite(audio).all():
            raise ValueError("Invalid audio embeddings")
        norms = np.linalg.norm(audio, axis=1, keepdims=True)
        self.audio = audio / np.maximum(norms, 1e-12)
        self.artist = self.artist.astype(np.int32)
        self.album = self.album.astype(np.int32)

    def encode(self, ids):
        ids = np.asarray(ids)
        positions = np.searchsorted(self.ids, ids)
        if np.any(positions >= len(self.ids)) or not np.array_equal(self.ids[positions], ids):
            raise ValueError("Item outside catalog")
        return positions.astype(np.int32)


class History:
    def __init__(self, events, catalog):
        self.catalog = catalog
        self.events = events.sort_values(["user_id", "timestamp", "_row"], kind="stable").reset_index(drop=True)
        self.users, u = np.unique(self.events.user_id, return_inverse=True)
        self.items = catalog.encode(self.events.item_id.to_numpy())
        self.times = self.events.timestamp.to_numpy()
        self.ptr = np.r_[0, np.cumsum(np.bincount(u, minlength=len(self.users)))]
        self.x = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, self.items)),
                                   shape=(len(self.users), len(catalog.ids)))
        self.x.sum_duplicates()
        self.x.data.fill(1)
        self.x.sort_indices()
        self.popularity = np.asarray(self.x.sum(axis=0)).ravel().astype(np.float32)
        self.now = int(self.times.max()) if len(self.times) else 0
        recent = self.events[self.events.timestamp > self.now - 604800].drop_duplicates(["user_id", "item_id"])
        self.recent_popularity = np.bincount(catalog.encode(recent.item_id), minlength=len(catalog.ids)).astype(np.float32)
        self.item_last_time = np.full(len(catalog.ids), -1, dtype=np.int64)
        np.maximum.at(self.item_last_time, self.items, self.times)

    def positions(self, user_ids):
        return pd.Index(self.users).get_indexer(user_ids)

    def sequence(self, position):
        if position < 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
        lo, hi = self.ptr[position:position + 2]
        return self.items[lo:hi], self.times[lo:hi]

    def context(self, user_ids, length=0, decay=True):
        positions = self.positions(user_ids)
        rows, cols, values = [], [], []
        for row, position in enumerate(positions):
            items, _ = self.sequence(position)
            if length:
                items = items[-length:]
            half_life = max(length / 2, 1) if length else 50
            weights = np.exp2(-np.arange(len(items) - 1, -1, -1) / half_life) if decay else np.ones(len(items))
            rows.extend([row] * len(items))
            cols.extend(items)
            values.extend(weights)
        return sparse.csr_matrix((np.asarray(values, dtype=np.float32), (rows, cols)),
                                 shape=(len(positions), len(self.catalog.ids)))

    def mask_seen(self, scores, positions):
        for row, position in enumerate(positions):
            if position >= 0:
                scores[row, self.x.indices[self.x.indptr[position]:self.x.indptr[position + 1]]] = -np.inf


def validate_submission(frame, sample, history):
    if list(frame.columns) != ["user_id", "item_id"]:
        raise ValueError("Wrong columns")
    if frame.isna().any().any() or not frame.user_id.is_unique:
        raise ValueError("Missing values or duplicate users")
    if frame.user_id.tolist() != sample.user_id.tolist():
        raise ValueError("User IDs/order differ from sample")
    positions = history.positions(frame.user_id)
    for text, pos in zip(frame.item_id, positions):
        items = np.array([int(x) for x in text.split()], dtype=np.int64)
        if len(items) != 10 or len(np.unique(items)) != 10:
            raise ValueError("Need exactly ten distinct items")
        codes = history.catalog.encode(items)
        if pos >= 0 and np.isin(codes, history.x[pos].indices).any():
            raise ValueError("Seen item in submission")
