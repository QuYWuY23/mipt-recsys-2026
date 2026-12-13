import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from recsys.data import History, ndcg_per_user, metrics
from recsys.nightly import exact_top, round_robin, sampled_positions, rank_normalize, sequence_scores, train_sequence, scaled_optimizer_step
from recsys.sequential import SASRec, encode_histories
from test_recsys import ToyCatalog, events


class NightlyTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_training_with_dropout_and_shuffle(self):
        torch.set_num_threads(1)
        device = getattr(self, '_resume_device', 'cpu')
        cat = ToyCatalog()
        h = History(events([(u, 100 + (i+u)%30, i) for u in range(1,7) for i in range(12)]), cat)
        cfg = dict(seed=42, monitor_users=2, data_sha256={'train':'fixture'}, save_training_state=True,
                   sasrec=dict(dimension=8, blocks=1, heads=2, max_length=8,
                   dropout=.2, id_dropout=.1, batch_size=2, learning_rate=.001,
                   weight_decay=.0001, max_epochs=3, patience=3, ce_chunk=8))
        stage = SimpleNamespace(history=h, users=h.users, catalog=cat, cutoff=11)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            full, _ = train_sequence('sasrec_id',stage,cfg,device,path/'full',time.monotonic()+60,fixed_epochs=3)
            train_sequence('sasrec_id',stage,cfg,device,path/'partial',time.monotonic()+60,fixed_epochs=1)
            resumed, count = train_sequence('sasrec_id',stage,cfg,device,path/'resumed',time.monotonic()+60,
                                           fixed_epochs=3,resume_from=path/'partial/latest.pt')
            self.assertEqual(count,3)
            for name, value in full.state_dict().items():
                torch.testing.assert_close(value,resumed.state_dict()[name],rtol=0,atol=0)
            completed, count = train_sequence('sasrec_id',stage,cfg,device,path/'completed',time.monotonic()+60,
                                             fixed_epochs=3,resume_from=path/'resumed/latest.pt')
            self.assertEqual(count,3)
            for name, value in full.state_dict().items():
                torch.testing.assert_close(value,completed.state_dict()[name],rtol=0,atol=0)
            wrong = SimpleNamespace(history=h, users=h.users, catalog=cat, cutoff=12)
            with self.assertRaises(AssertionError):
                train_sequence('sasrec_id',wrong,cfg,device,path/'wrong',time.monotonic()+60,
                               fixed_epochs=3,resume_from=path/'partial/latest.pt')

    def test_real_grad_scaler_skips_overflow_and_then_updates(self):
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad(): model.weight.fill_(1.)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=65536.)
        loss = model.weight.half().sum()
        scaler.scale(loss).backward()
        self.assertFalse(torch.isfinite(model.weight.grad).all())
        step = scaled_optimizer_step(model, optimizer, scaler)
        self.assertFalse(step["stepped"])
        self.assertEqual(step["scale"], 32768.)
        self.assertEqual(model.weight.item(), 1.)
        optimizer.zero_grad()
        scaler.scale(model.weight.half().sum()).backward()
        step = scaled_optimizer_step(model, optimizer, scaler)
        self.assertTrue(step["stepped"])
        self.assertAlmostEqual(model.weight.item(), .9, places=6)

    def test_genuine_nonfinite_gradient_still_fails_without_scaling(self):
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        model.weight.grad = torch.full_like(model.weight, float("inf"))
        with self.assertRaises(RuntimeError):
            scaled_optimizer_step(model, optimizer, torch.amp.GradScaler("cpu", enabled=False))

    def test_metric_keeps_retrieval_misses_and_manual_discounts(self):
        pred = np.array([[10, 11], [10, 11], [10, 11]])
        truth = np.array([10, 11, 99])
        np.testing.assert_allclose(ndcg_per_user(pred, truth), [1, 1 / np.log2(3), 0])
        self.assertAlmostEqual(metrics(pred, truth)["ndcg10"], (1 + 1 / np.log2(3)) / 3)

    def test_frozen_ties_and_seen_mask(self):
        score = np.array([1., 1., -np.inf, 2., 1.])
        pop = np.array([5., 8., 99., 0., 8.])
        np.testing.assert_array_equal(exact_top(score, pop, 4), [3, 1, 4, 0])

    def test_round_robin_matches_independent_reference(self):
        a = np.array([3, 1, 5, 6]); b = np.array([3, 5, 2, 4])
        expected = []
        for pair in zip(a, b):
            for value in pair:
                if value not in expected: expected.append(value)
        np.testing.assert_array_equal(round_robin(a, b, 5), expected[:5])

    def test_negative_sampling_never_inserts_missing_positive(self):
        pool = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]])
        rows, positions = sampled_positions(pool, np.array([4, 99]), negatives=3, seed=4)
        np.testing.assert_array_equal(rows, [0])
        self.assertEqual(len(positions[0]), 4)
        self.assertIn(4, pool[0, positions[0]])
        self.assertEqual(len(np.unique(positions[0])), 4)

    def test_rank_blend_invariant_to_monotone_score_scale(self):
        scores = np.array([[2., 2., -1., 4.]])
        candidates = np.array([[4, 3, 2, 1]])
        np.testing.assert_array_equal(rank_normalize(scores, candidates), rank_normalize(scores * 9 + 12, candidates))
        np.testing.assert_array_equal(np.argsort(-rank_normalize(scores, candidates)[0]), [3, 1, 0, 2])

    def test_candidate_sequence_scores_equal_full_catalog_logits(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        cat = ToyCatalog()
        h = History(events([(1, 100, 0), (1, 101, 1), (2, 102, 0), (2, 103, 1)]), cat)
        cfg = dict(dimension=8, blocks=1, heads=2, max_length=6, dropout=0., id_dropout=0., batch_size=2, seed=42)
        stage = SimpleNamespace(history=h, users=np.array([1, 2]), candidates=np.array([[4, 6, 8], [5, 7, 9]]), cfg={"k": 3})
        model = SASRec(cat, cfg, "metadata_audio").eval()
        result = sequence_scores(stage, model, "cpu")
        tokens, lengths = encode_histories(h, stage.users, 6)
        with torch.no_grad():
            states = model(torch.from_numpy(tokens))[torch.arange(2), torch.from_numpy(lengths - 1)]
            full = (states @ model.output_vectors().T).numpy()
        np.testing.assert_allclose(result, np.take_along_axis(full, stage.candidates, axis=1), rtol=1e-5, atol=1e-6)

    def test_chunked_training_matches_full_catalog_gradient_update(self):
        torch.set_num_threads(1)
        cat = ToyCatalog()
        h = History(events([(1, 100 + i, i) for i in range(10)] + [(2, 110 + i, i) for i in range(10)]), cat)
        cfg = dict(seed=42, monitor_users=2, data_sha256={},
                   sasrec=dict(dimension=8, blocks=1, heads=2, max_length=8,
                   dropout=0., id_dropout=0., batch_size=2, learning_rate=.001,
                   weight_decay=0., max_epochs=1, patience=1, ce_chunk=1000))
        stage = SimpleNamespace(history=h, users=np.array([1, 2]), catalog=cat, cutoff=9)
        gradients = []
        adam = torch.optim.AdamW
        def capture_optimizer(parameters, **kwargs):
            optimizer = adam(parameters, **kwargs)
            original_step = optimizer.step
            def step(*args, **kw):
                gradients.append([p.grad.detach().clone() for group in optimizer.param_groups for p in group["params"]])
                return original_step(*args, **kw)
            optimizer.step = step
            return optimizer
        with tempfile.TemporaryDirectory() as folder:
            with patch("torch.optim.AdamW", side_effect=capture_optimizer):
                full, _ = train_sequence("sasrec_metadata_audio", stage, cfg, "cpu", Path(folder) / "full", time.monotonic() + 30, fixed_epochs=1)
                cfg["sasrec"]["ce_chunk"] = 1
                chunked, _ = train_sequence("sasrec_metadata_audio", stage, cfg, "cpu", Path(folder) / "chunked", time.monotonic() + 30, fixed_epochs=1)
        # Compare actual accumulated gradients. Adam can amplify roundoff in
        # theoretically zero key biases, which cancel in softmax attention.
        self.assertEqual(len(gradients), 2)
        for a, b in zip(*gradients):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)
        tokens, _ = encode_histories(h, stage.users, cfg["sasrec"]["max_length"])
        with torch.no_grad():
            torch.testing.assert_close(full.eval()(torch.from_numpy(tokens)), chunked.eval()(torch.from_numpy(tokens)), atol=2e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
