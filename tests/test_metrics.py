import numpy as np

from aigi.evaluate import choose_by_decision
from aigi.metrics import bootstrap_facc, cutoff_from_validation, scores_to_metrics

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
P = np.array([.1, .2, .3, .6, .4, .7, .8, .9])


def test_metrics_by_hand():
    m = scores_to_metrics(Y, P)
    assert (m["RAcc"], m["FAcc"], m["Acc"]) == (75, 75, 75)


def test_validation_cutoff_separates_separable_scores():
    y, p = np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4], dtype=np.float32)
    m = scores_to_metrics(y, p, cutoff_from_validation(y, p))
    assert m["Acc"] == 100


def test_interval_contains_the_estimate():
    low, high = bootstrap_facc(Y, P, 0.5, 500, 0)
    assert low <= 75 <= high


def test_gradcam_images_are_chosen_by_decision():
    assert dict(choose_by_decision(Y, P)) == {"caught fake": 7, "false alarm": 3, "missed fake": 4}
