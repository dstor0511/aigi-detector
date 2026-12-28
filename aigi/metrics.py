"""AIGIBench metrics, the validation cut-off and bootstrap intervals."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_curve


def scores_to_metrics(y, p, cutoff=0.5):
    """R.Acc, F.Acc, Acc and A.P. in percent. An image is called fake when its score > cutoff."""
    fake = p > cutoff
    return {"RAcc": 100 * np.mean(~fake[y == 0]), "FAcc": 100 * np.mean(fake[y == 1]),
            "Acc": 100 * np.mean(fake == (y == 1)), "AP": 100 * average_precision_score(y, p)}


def cutoff_from_validation(y, p):
    """Cut-off with the best balanced accuracy on validation data, never on a test set.

    roc_curve calls a score positive when it is >= the threshold; the next lower float turns
    that into the strict > used by scores_to_metrics. The step is taken in the precision of the
    scores: a smaller step would be rounded away in the comparison.
    """
    fpr, tpr, thresholds = roc_curve(y, p)
    best = np.argmax(tpr - fpr)
    return float(np.nextafter(p.dtype.type(min(thresholds[best], 1.0)), p.dtype.type(-1)))


def bootstrap_facc(y, p, cutoff, n, seed):
    """95% interval for F.Acc, resampling the generated test images."""
    hits = (p[y == 1] > cutoff).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(hits), (n, len(hits)))
    return tuple(100 * np.percentile(hits[draws].mean(axis=1), [2.5, 97.5]))
