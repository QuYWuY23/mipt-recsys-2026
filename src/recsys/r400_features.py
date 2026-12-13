"""History-only context and label-free source confidence for fixed R400."""
import numpy as np

CONTEXT = ['context10_log_length', 'context10_artist_share', 'context10_album_share',
           'audio_last10_max', 'context10_old_similarity', 'context10_no_old']
CONFIDENCE = ['teacher_zscore', 'sasrec_zscore', 'teacher_top1_top10_gap',
              'sasrec_top1_top10_gap', 'sources_top20_overlap']


def features(stage, rows, chosen, block):
    result = []
    for row, positions in zip(rows, chosen):
        items = stage.candidates[row, positions]
        if block == 'context10':
            history, _ = stage.history.sequence(stage.positions[row])
            tail, previous = history[-10:], history[:-10]
            audio = stage.catalog.audio
            profile = audio[tail].mean(axis=0)
            similarity = 0.
            if len(previous):
                older = audio[previous].mean(axis=0)
                similarity = float(profile @ older / max(np.linalg.norm(profile) * np.linalg.norm(older), 1e-12))
            result.append(np.column_stack([
                np.full(len(items), np.log1p(len(tail))),
                (stage.catalog.artist[items, None] == stage.catalog.artist[tail]).mean(axis=1),
                (stage.catalog.album[items, None] == stage.catalog.album[tail]).mean(axis=1),
                (audio[items] @ audio[tail].T).max(axis=1),
                np.full(len(items), similarity), np.full(len(items), not len(previous))]))
        elif block == 'confidence':
            arrays = [np.asarray(stage.teacher[row], dtype=np.float64),
                      np.asarray(stage.neural[row], dtype=np.float64)]
            orders = [np.lexsort((stage.candidates[row], -values)) for values in arrays]
            normalized = [(values[positions] - values.mean()) / max(values.std(), 1e-6) for values in arrays]
            gaps = [np.full(len(items), values[order[0]] - values[order[9]])
                    for values, order in zip(arrays, orders)]
            overlap = len(np.intersect1d(orders[0][:20], orders[1][:20])) / 20.
            result.append(np.column_stack([*normalized, *gaps, np.full(len(items), overlap)]))
        else:
            raise ValueError(block)
    matrix = np.concatenate(result).astype(np.float32)
    assert np.isfinite(matrix).all()
    return matrix
