"""Probes: Google's kNN and least-squares linear probe (paper S18.1), and tuned linear probes whose
hyperparameters are chosen by cross-validation inside the training labels only.

Nothing in this file ever receives test labels: every `fit_*` takes (X_train, y_train) and returns a
predictor. Metrics are computed by the caller.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

# Sweep for the tuned logistic probe: feature scaling x inverse-L2 strength C x class weight.
# Raw embeddings are unit-length 64-vectors (each feature is ~0.1 in size), so useful C values sit
# well above scikit-learn's default of 1; standardised features (zero mean, unit variance, fitted
# on the training rows only) need smaller ones.
C_GRID = {"raw": (1.0, 10.0, 100.0, 1e3, 1e4, 1e5), "standardized": (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)}
CLASS_WEIGHTS = (None, "balanced")
SCALE_NO_CV, C_NO_CV = "raw", 100.0   # used when a class has a single label and CV is impossible
RIDGE_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # ridge alpha = value * n_train
MAX_FOLDS = 5


# ----------------------------------------------------------------------------------- metrics
def balanced_accuracy(y_true, y_pred):
    """Mean per-class recall over the classes present in y_true."""
    y_true = np.asarray(y_true)
    classes, inv = np.unique(y_true, return_inverse=True)
    hit = np.bincount(inv, weights=(np.asarray(y_pred) == y_true), minlength=len(classes))
    return float((hit / np.bincount(inv, minlength=len(classes))).mean())


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype="float64")
    ss_res = ((y_true - np.asarray(y_pred, dtype="float64")) ** 2).sum()
    return float(1 - ss_res / ((y_true - y_true.mean()) ** 2).sum())


def score(task, y_true, y_pred):
    return r2_score(y_true, y_pred) if task == "regression" else balanced_accuracy(y_true, y_pred)


# ------------------------------------------------------------------------- Google's predictors
def knn_neighbors(Xtr, Xte, kmax, chunk=8192):
    """Indices of the kmax nearest training rows (L2) for every test row, nearest first."""
    kmax = min(kmax, len(Xtr))
    Xtr = np.asarray(Xtr, dtype="float32")
    sq = (Xtr ** 2).sum(1)
    out = np.empty((len(Xte), kmax), dtype="int64")
    for s in range(0, len(Xte), chunk):
        d = sq[None, :] - 2.0 * (np.asarray(Xte[s:s + chunk], dtype="float32") @ Xtr.T)
        if kmax == 1:
            out[s:s + chunk, 0] = d.argmin(1)
            continue
        part = np.argpartition(d, kmax - 1, axis=1)[:, :kmax]
        order = np.take_along_axis(d, part, 1).argsort(1)
        out[s:s + chunk] = np.take_along_axis(part, order, 1)
    return out


def knn_vote(nbr_labels, k, task):
    """kNN prediction from neighbour labels (nearest first). Classification is a majority vote
    with ties going to the nearest neighbour among the tied classes; regression is the mean."""
    lab = nbr_labels[:, :k]
    if task == "regression":
        return lab.mean(1)
    if lab.shape[1] == 1:
        return lab[:, 0]
    counts = (lab[:, :, None] == lab[:, None, :]).sum(2)          # votes for each neighbour's class
    return lab[np.arange(len(lab)), counts.argmax(1)]             # argmax keeps the nearest on ties


class LeastSquares:
    """Paper S18.1 linear probe: ordinary least squares with an intercept and no regularisation
    (the lambda -> 0 limit of scikit-learn's RidgeClassifier / Ridge). Classification is
    one-vs-rest on {-1, +1} targets, predicting the class with the highest output. When there are
    fewer samples than features the minimum-norm solution is used."""

    def __init__(self, task):
        self.task = task

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        if self.task == "regression":
            T = np.asarray(y, dtype="float64")[:, None]
        else:
            self.classes_ = np.unique(y)
            T = np.where(np.asarray(y)[:, None] == self.classes_[None, :], 1.0, -1.0)
        self.xm_, self.tm_ = X.mean(0), T.mean(0)
        self.W_ = np.linalg.lstsq(X - self.xm_, T - self.tm_, rcond=None)[0]
        return self

    def predict(self, X):
        out = (np.asarray(X, dtype="float64") - self.xm_) @ self.W_ + self.tm_
        return out[:, 0] if self.task == "regression" else self.classes_[out.argmax(1)]


# --------------------------------------------------------------------------- tuned probes
def n_inner_folds(y, task):
    """Folds for the inner CV: up to 5, limited by the smallest class (or by n for regression).
    Returns 0 when CV is impossible."""
    if task == "regression":
        k = min(MAX_FOLDS, len(y))
    else:
        k = min(MAX_FOLDS, int(np.unique(y, return_counts=True)[1].min()))
    return k if k >= 2 else 0


class ScaledLogReg:
    """Multinomial logistic regression (L2, lbfgs) on raw or standardised features. The
    standardisation statistics come from the rows passed to fit()."""

    def __init__(self, scale, C, class_weight):
        self.scale, self.C, self.class_weight = scale, C, class_weight

    def _t(self, X):
        X = np.asarray(X, dtype="float64")
        return (X - self.mu_) / self.sd_ if self.scale == "standardized" else X

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        if self.scale == "standardized":
            self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        self.m_ = LogisticRegression(C=self.C, class_weight=self.class_weight, max_iter=2000, tol=1e-4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.m_.fit(self._t(X), y)
        return self

    def predict(self, X):
        return self.m_.predict(self._t(X))


def fit_logreg_cv(X, y, seed, c_grid=None, class_weights=CLASS_WEIGHTS):
    """Logistic regression with feature scaling, C and class weight chosen by stratified k-fold CV
    on (X, y) alone, scored by balanced accuracy. Ties go to raw features, then to the stronger
    regularisation, then to no class weights.

    With one label in some class a held-out fold would remove that class from training, so CV
    cannot run; the probe then uses the fixed setting SCALE_NO_CV, C_NO_CV, class_weight=None
    (fixed before any result was seen). Returns (fitted model, info dict)."""
    c_grid = c_grid or C_GRID
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y)
    k = n_inner_folds(y, "classification")
    if k == 0:
        return ScaledLogReg(SCALE_NO_CV, C_NO_CV, None).fit(X, y), {
            "scale": SCALE_NO_CV, "C": C_NO_CV, "class_weight": "none", "cv_folds": 0,
            "cv_score": np.nan}
    folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    # with equal class counts in every training fold, "balanced" is identical to no weights
    equal = all(len(set(np.unique(y[tr], return_counts=True)[1])) == 1 for tr, _ in folds)
    best = None
    for scale, cs in c_grid.items():
        for cw in class_weights:
            if cw == "balanced" and equal:
                continue
            for C in cs:
                s = [balanced_accuracy(y[va], ScaledLogReg(scale, C, cw).fit(X[tr], y[tr]).predict(X[va]))
                     for tr, va in folds]
                cand = (round(float(np.mean(s)), 10), scale == "raw", -C, cw is None)
                if best is None or cand > best[0]:
                    best = (cand, scale, C, cw)
    _, scale, C, cw = best
    return ScaledLogReg(scale, C, cw).fit(X, y), {"scale": scale, "C": C, "class_weight": cw or "none",
                                                  "cv_folds": k, "cv_score": best[0][0]}


class _Ridge:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64")
        self.xm_, self.ym_ = X.mean(0), y.mean()
        Xc = X - self.xm_
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.w_ = np.linalg.solve(A, Xc.T @ (y - self.ym_))
        return self

    def predict(self, X):
        return (np.asarray(X, dtype="float64") - self.xm_) @ self.w_ + self.ym_


def fit_ridge_cv(X, y, seed, grid=RIDGE_GRID):
    """Ridge regression (the regression counterpart of the tuned logistic probe): alpha chosen by
    k-fold CV on (X, y) alone, scored by mean squared error. Ties go to the stronger penalty."""
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    k = n_inner_folds(y, "regression")
    folds = list(KFold(k, shuffle=True, random_state=seed).split(X))
    best = None
    for a in grid:
        mse = np.mean([((_Ridge(a * len(tr)).fit(X[tr], y[tr]).predict(X[va]) - y[va]) ** 2).mean()
                       for tr, va in folds])
        cand = (-round(float(mse), 12), a)
        if best is None or cand > best[0]:
            best = (cand, a)
    a = best[1]
    return _Ridge(a * len(X)).fit(X, y), {"scale": "raw", "C": a, "class_weight": "", "cv_folds": k,
                                          "cv_score": -best[0][0]}


def fit_tuned(task, X, y, seed):
    return fit_ridge_cv(X, y, seed) if task == "regression" else fit_logreg_cv(X, y, seed)


# --------------------------------------------------------------- unsupervised change (S18.1)
def change_dot_product(X_pair, y, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Paper eq. 8: d = (1 - cos(before, after)) / 2, thresholded at the value in `thresholds`
    that maximises balanced accuracy ON THE TEST SET. That is Google's protocol for this one
    unsupervised trial; it uses test labels by design and is reported only as a reproduction."""
    h = X_pair.shape[1] // 2
    a, b = X_pair[:, :h], X_pair[:, h:]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    d = (1 - cos) / 2
    scores = [balanced_accuracy(y, (d > t).astype(int)) for t in thresholds]
    i = int(np.argmax(scores))
    return scores[i], thresholds[i], d
