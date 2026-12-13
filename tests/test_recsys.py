import json
import gc
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recsys.data import (History, merge_histories, metrics, ndcg_per_user, temporal_split,
                         top_indices, validate_submission)
from recsys.ensemble import candidate_report, contributions, fuse_sources
from recsys.ranking import FeatureBuilder, training_examples
from recsys.retrieval import Retrieval, Source, fit_knn_graphs, fit_transitions, generate_source


def events(rows):
    frame = pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"])
    frame["_row"] = np.arange(len(frame))
    return frame


class ToyCatalog:
    def __init__(self, n=30):
        self.ids = np.arange(n, dtype=np.int32) + 100
        self.artist = np.arange(n, dtype=np.int32) // 3
        self.album = np.arange(n, dtype=np.int32) // 2
        self.audio = np.eye(n, dtype=np.float32)

    def encode(self, ids):
        result = np.asarray(ids) - 100
        if np.any((result < 0) | (result >= len(self.ids))):
            raise ValueError("Invalid item")
        return result.astype(np.int32)


def source(ids, scores=None):
    ids = np.asarray(ids, dtype=np.int32)
    return SimpleNamespace(ids=ids, scores=np.ones_like(ids, dtype=np.float32) if scores is None else scores)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.cat = ToyCatalog()
        self.history = History(events([(1, 100, 0), (1, 101, 2), (2, 102, 1), (2, 103, 2)]), self.cat)

    def test_metric_manual(self):
        result = ndcg_per_user(np.tile(np.arange(10), (3, 1)), [0, 9, 20])
        np.testing.assert_allclose(result, [1, 1 / np.log2(11), 0])

    def test_temporal_stable_ties_and_repeat(self):
        data = events([(1, 100, 0), (1, 101, 1), (1, 100, 2), (1, 108, 2), (1, 107, 2)])
        h, targets = temporal_split(data, 1, 1)
        self.assertEqual(h.item_id.tolist(), [100, 101])
        self.assertEqual(targets.item_id.tolist(), [108])
        self.assertTrue(temporal_split(data, 1, 0)[1].empty)

    def test_future_changes_do_not_change_history(self):
        data = events([(1, 100, 0), (1, 101, 1), (1, 108, 3)])
        a = temporal_split(data, 1, 5)[0]
        data.loc[2, "item_id"] = 109
        pd.testing.assert_frame_equal(a, temporal_split(data, 1, 5)[0])

    def test_topk_ties_on_boundary(self):
        ids = np.array([105, 101, 103, 102])
        selected = top_indices(np.array([1., 1., 2., 1.]), ids, 3)
        self.assertEqual(ids[selected].tolist(), [103, 101, 102])
        with self.assertRaises(ValueError):
            top_indices(np.array([np.nan, -np.inf]), np.arange(2), 1)

    def test_merge_preserves_multiplicity_and_test_order(self):
        a = events([(1, 100, 1), (1, 100, 1), (1, 101, 1), (2, 105, 2)])
        b = events([(1, 101, 1), (1, 100, 1), (1, 102, 3)])
        merged = merge_histories(a, b)
        self.assertEqual(merged[merged.user_id == 1].item_id.tolist(), [101, 100, 100, 102])
        self.assertEqual(len(merged), 5)
        self.assertEqual(len(merge_histories(a, a)), len(a))

    def test_recency_and_unknown_users(self):
        context = self.history.context([1, 999], 1).toarray()
        self.assertEqual(context[0, 1], 1)
        self.assertEqual(context[0, 0], 0)
        self.assertEqual(context[1].sum(), 0)

    def test_seen_mask(self):
        scores = np.ones((2, 30), dtype=np.float32)
        self.history.mask_seen(scores, self.history.positions([1, 999]))
        self.assertTrue(np.isneginf(scores[0, :2]).all())
        self.assertTrue(np.isfinite(scores[1]).all())

    def test_knn_block_result(self):
        x = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=np.float32))
        graph = fit_knn_graphs(x, [0.5], 2, 2, progress=lambda *a, **k: None)[0.5]
        expected = (x.T @ x).toarray()
        pop = np.asarray(x.sum(axis=0)).ravel()
        expected /= np.sqrt(pop[:, None] * pop[None, :])
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(graph.toarray(), expected)

    def test_transition_user_boundary_and_direction(self):
        matrix = fit_transitions(self.history, smoothing=0).toarray()
        self.assertEqual(matrix[0, 1], 1)
        self.assertEqual(matrix[2, 3], 1)
        self.assertEqual(matrix[1, 2], 0)
        self.assertEqual(matrix[1, 0], 0)

    def test_fusion_and_reload(self):
        sources = {"a": source([np.arange(10)]), "b": source([np.arange(9, -1, -1)])}
        ids, features = contributions(list(sources.values()), 0)
        self.assertEqual(len(ids), 10)
        self.assertGreater(features[0, 0], features[-1, 0])
        with tempfile.TemporaryDirectory() as directory:
            fused = fuse_sources(sources, {"a": 1}, Path(directory) / "out", 10)
            self.assertEqual(fused.ids[0].tolist(), list(range(10)))
            np.testing.assert_array_equal(Source(Path(directory) / "out").ids, fused.ids)
            del fused
            gc.collect()

    def test_missing_targets_remain_zero(self):
        pool = source([np.arange(2, 12), np.arange(4, 14)])
        report = candidate_report({"a": pool}, pool, np.array([0, 4]))
        self.assertEqual(metrics(pool.ids[:, :10], [0, 4])["users"], 2)
        self.assertEqual(metrics(pool.ids[:, :10], [0, 4])["ndcg10"], 0.5)

    def test_ranker_examples_no_target_injection(self):
        pool = source([np.arange(2, 22), np.arange(4, 24)])
        builder = FeatureBuilder(self.history, [1, 2], {"toy": pool}, pool)
        x, labels, groups, info = training_examples(builder, np.array([0, 5]), 2, negatives=4)
        self.assertEqual(info["missed_groups"], 1)
        self.assertEqual(labels.sum(), 1)
        self.assertEqual(groups.tolist(), [5])
        self.assertEqual(x.shape[1], len(builder.names))
        self.assertFalse(np.isinf(x).any())

    def test_submission_validation(self):
        sample = pd.DataFrame({"user_id": [1], "item_id": [""]})
        valid = pd.DataFrame({"user_id": [1], "item_id": [" ".join(map(str, range(102, 112)))]})
        validate_submission(valid, sample, self.history)
        valid.loc[0, "item_id"] = " ".join(map(str, range(100, 110)))
        with self.assertRaises(ValueError):
            validate_submission(valid, sample, self.history)

    def test_real_retrieval_and_ranker_smoke(self):
        from recsys.ranking import fit_ranker, predict_ranker, save_ranker
        from lightgbm import Booster
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/cpu_ensemble.json").read_text())
        cfg.update(threads=1, graph_neighbors=5, graph_block_size=10, retrieval_depth=20)
        cfg["als"]["iterations"] = 2
        cfg["ranker"]["iterations"] = 2
        rows = [(u, 100 + (u + offset) % 20, offset) for u in range(50) for offset in range(3)]
        h = History(events(rows), self.cat)
        model = Retrieval(h, cfg).fit()
        with tempfile.TemporaryDirectory() as directory:
            users = np.arange(50)
            generated = generate_source(model, "als", users, Path(directory) / "als")
            truth = generated.ids[:, 0].copy()
            builder = FeatureBuilder(h, users, {"als": generated}, generated)
            x, y, groups, _ = training_examples(builder, truth, 3, 10)
            ranker = fit_ranker([(x, y, groups)], cfg, builder.names)
            prediction = predict_ranker(ranker, builder, [20])[20]
            checkpoint_path = Path(directory) / "модель.txt"
            save_ranker(ranker, checkpoint_path)
            loaded = Booster(model_str=checkpoint_path.read_text(encoding="utf-8"))
            np.testing.assert_allclose(loaded.predict(x), ranker.booster_.predict(x))
            self.assertEqual(prediction.shape, (50, 10))
            for user, items in zip(users, prediction):
                self.assertFalse(np.isin(items, h.x[user].indices).any())
            del generated, builder
            gc.collect()


if __name__ == "__main__":
    unittest.main()
