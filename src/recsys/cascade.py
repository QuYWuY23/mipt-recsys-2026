"""Label-free shortlist construction and features for a temporal cascade."""
import numpy as np
from .data import top_indices

TREE_FEATURES = ['teacher_score', 'teacher_rank', 'teacher_gap',
                 'in_tree_shortlist', 'in_sasrec_shortlist', 'in_both_shortlists']


def ranks(scores, items):
    order = np.lexsort((items, -np.asarray(scores)))
    result = np.empty(len(order), dtype=np.int32)
    result[order] = np.arange(1, len(order) + 1)
    return result


def shortlist_positions(candidates, tree, neural, per_source):
    """Natural union, padded with -1; no truth/labels argument by design."""
    assert candidates.shape == tree.shape == neural.shape
    assert 10 <= per_source <= candidates.shape[1]
    result = np.full((len(candidates), min(2 * per_source, candidates.shape[1])), -1, dtype=np.int32)
    for row, items in enumerate(candidates):
        assert np.isfinite(tree[row]).all() and np.isfinite(neural[row]).all()
        chosen = np.union1d(top_indices(tree[row], items, per_source),
                            top_indices(neural[row], items, per_source))
        result[row, :len(chosen)] = chosen
    return result


def natural_training_selection(pool, truth, positions):
    rows, selected = [], []
    for row, chosen in enumerate(positions):
        chosen = chosen[chosen >= 0]
        assert len(np.unique(chosen)) == len(chosen)
        if np.any(pool[row, chosen] == truth[row]):
            rows.append(row)
            selected.append(chosen)
    return np.asarray(rows, dtype=np.int32), selected


def teacher_features(items, tree, neural, chosen, per_source):
    tr, nr = ranks(tree, items), ranks(neural, items)
    ti, ni = tr[chosen] <= per_source, nr[chosen] <= per_source
    return np.column_stack([tree[chosen], tr[chosen], tree.max() - tree[chosen],
                            ti, ni, ti & ni]).astype(np.float32)


def finite_pool_metrics(pool, truth, scores):
    """Accept -inf for excluded candidates, while requiring ten eligible items."""
    pred = np.stack([items[top_indices(score, items, 10)] for items, score in zip(pool, scores)])
    values = ((pred == truth[:, None]) / np.log2(np.arange(10) + 2)).sum(axis=1)
    return pred, values


def paired_bootstrap(candidate, baseline, seed=20261206, repetitions=10000):
    delta = np.asarray(candidate, dtype=np.float64) - baseline
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(repetitions)])
    return dict(mean_delta=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                users=len(delta), repetitions=repetitions, seed=seed,
                note='Paired user bootstrap conditional on fitted models; reused temporal splits')
