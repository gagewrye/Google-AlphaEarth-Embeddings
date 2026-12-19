"""Synthetic-data tests for the OlmoEarth comparison (aef_eval/olmoearth_check.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aef_eval import olmoearth_check as oc  # noqa: E402


def test_fold_count_matches_olmoearth():
    # balanced_trial.aef_num_folds docstring: 49 -> 296, 68 -> 273, 300 -> 202
    assert oc.aef_num_folds(49) == 296
    assert oc.aef_num_folds(68) == 273
    assert oc.aef_num_folds(300) == 202
    assert oc.aef_num_folds(200) == 217
    assert oc.aef_num_folds(1) == 1


def test_knn_olmo_recovers_separated_classes():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 64))
    y = np.repeat(np.arange(3), 30)
    X = centers[y] + 0.05 * rng.normal(size=(90, 64))
    p = oc.knn_olmo(X[::2], y[::2], X[1::2], 5, 3)
    assert (p == y[1::2]).all()


def test_knn_olmo_weights_by_similarity():
    # one very close neighbour of class 1 outvotes two distant ones of class 0 at k=3
    Xtr = np.array([[1.0, 0.0], [0.0, 1.0], [0.05, 1.0]])
    ytr = np.array([1, 0, 0])
    assert oc.knn_olmo(Xtr, ytr, np.array([[1.0, 0.01]]), 3, 2)[0] == 1


def test_pooled_draw_is_balanced_and_eval_is_remainder():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(50, int), np.ones(20, int)]
    is_train = rng.random(70) < 0.5
    lonlat = np.c_[rng.uniform(30, 40, 70), rng.uniform(0, 10, 70)]
    draws = oc.draws_for("olmoearth_pooled", "x", y, is_train, 10, 0)
    assert len(draws) == oc.aef_num_folds(10)
    d = draws[0]
    assert np.bincount(y[d]).tolist() == [10, 10]
    ev = oc.eval_mask("olmoearth_pooled", d, is_train, lonlat)
    assert ev.sum() == 50 and not ev[d].any()
    ev_test = oc.eval_mask("pooled_draw_test", d, is_train, lonlat)
    assert not ev_test[is_train].any() and not ev_test[d].any()
    tr_only = oc.draws_for("train_draw_remainder", "x", y, is_train, 5, 0)[0]
    assert is_train[tr_only].all()


def test_buffer_drops_rows_near_training_points():
    lonlat = np.array([[0.0, 0.0], [0.005, 0.0], [0.5, 0.0]])   # 0, ~0.56 km, ~56 km
    ev = oc.eval_mask("pooled_buffered", np.array([0]), np.zeros(3, bool), lonlat)
    assert ev.tolist() == [False, False, True]
    d = oc.nearest_train_distance_m(lonlat[:1], lonlat[1:])
    assert 500 < d[0] < 600 and 55_000 < d[1] < 56_000


def test_metrics_balanced_vs_plain_accuracy():
    y = np.array([0] * 9 + [1])
    p = np.zeros(10, int)
    m = oc.metrics(y, p)
    assert m["accuracy"] == 0.9 and m["balanced_accuracy"] == 0.5
