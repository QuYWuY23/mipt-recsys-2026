"""Strict import of independently trained, time-safe retrieval sources."""
import numpy as np

from .retrieval import Source


def load_external_source(path, users, catalog_ids, history_timestamp, cutoff, fingerprints, depth):
    source = Source(path)
    info = source.metadata
    if not info.get("full_training") or not info.get("fixed_epochs"):
        raise ValueError("External OOF source requires a complete fixed-epoch run")
    if info.get("epoch_selection_uses_fold_targets", True):
        raise ValueError("External source selected epochs on this fold's targets")
    if info.get("training_cutoff") != cutoff or info.get("max_history_timestamp") != history_timestamp:
        raise ValueError("External source has the wrong temporal boundary")
    if info.get("data_sha256") != fingerprints:
        raise ValueError("External source data fingerprints differ")
    if not np.array_equal(np.load(source.path / "users.npy"), users):
        raise ValueError("External source user IDs/order differ")
    if not np.array_equal(np.load(source.path / "catalog.npy"), catalog_ids):
        raise ValueError("External source item mapping differs")
    if source.ids.shape != (len(users), depth) or source.scores.shape != source.ids.shape:
        raise ValueError("External source has the wrong retrieval depth")
    if np.any(source.ids < 0) or np.any(source.ids >= len(catalog_ids)):
        raise ValueError("External item code outside catalog")
    for row in source.ids:
        if len(np.unique(row)) != len(row):
            raise ValueError("Duplicate external candidates")
    return source
