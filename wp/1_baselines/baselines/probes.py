"""
Transfer methods, written once so every feature set goes through identical code.

Google's protocol (AlphaEarth Foundations paper, S18.1):
  knn      k nearest neighbours by L2 distance, majority vote (k = 1 and 3)
  linear   one-vs-rest least squares on {-1, +1} targets, no regularisation; highest score wins
This repo's models, for the rows that line up with the README:
  logreg   multinomial logistic regression with scikit-learn's default objective (L2, C = 1)
  mlp      128-64 MLP with BatchNorm and dropout 0.1 (the README's regularised MLP)

All of them take float32 arrays and integer class ids (1..11) and run on torch, CPU or GPU.
"""
import numpy as np
import torch

MANGROVE = 1


# ------------------------------------------------------------------ preprocessing
def fit_scaler(X):
    """Per-feature mean and std ignoring NaN (missing inputs). Constant features get std 1."""
    n = np.zeros(X.shape[1]); s = np.zeros(X.shape[1]); s2 = np.zeros(X.shape[1])
    for lo in range(0, len(X), 20_000):                   # chunked: no full-size temporaries
        x = np.asarray(X[lo:lo + 20_000], np.float64)
        ok = np.isfinite(x)
        x = np.where(ok, x, 0.0)
        n += ok.sum(0); s += x.sum(0); s2 += (x * x).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = s / n
        sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0).astype(np.float32)
    return mu, sd


def apply_scaler(X, mu, sd, scale=True):
    """z-score (or leave as is when scale=False); missing values become the training mean."""
    X = np.asarray(X, np.float32)
    if not X.flags.writeable or not X.flags.owndata:
        X = X.copy()
    for lo in range(0, len(X), 20_000):                   # in place, chunked
        x = X[lo:lo + 20_000]
        if scale:
            x -= mu
            x /= sd
            np.nan_to_num(x, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            bad = ~np.isfinite(x)
            if bad.any():
                x[bad] = np.broadcast_to(mu, x.shape)[bad]
    return X


def few_shot_index(y, n, rng):
    """n samples per class present in y (all of a class that has fewer)."""
    idx = []
    for c in np.unique(y):
        i = np.flatnonzero(y == c)
        idx.append(rng.choice(i, min(n, len(i)), replace=False))
    return np.concatenate(idx)


# ------------------------------------------------------------------ kNN
@torch.no_grad()
def knn_predict(Xtr, ytr, Xte, ks=(1, 3), device="cpu", chunk_mb=1024):
    """{k: predicted class} by L2 distance and majority vote; ties go to the nearest neighbour
    among the tied classes."""
    kmax = min(max(ks), len(ytr))
    A = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(ytr), dtype=torch.long, device=device)
    a2 = (A * A).sum(1)
    n_cls = int(yt.max()) + 1
    chunk = max(1, int(chunk_mb * 2 ** 20 / (4 * max(len(A), 1))))
    out = {k: [] for k in ks}
    for lo in range(0, len(Xte), chunk):
        B = torch.as_tensor(Xte[lo:lo + chunk], dtype=torch.float32, device=device)
        d = a2[None, :] - 2 * B @ A.T                     # + |b|^2, constant per row
        nn_idx = d.topk(kmax, dim=1, largest=False).indices
        lab = yt[nn_idx]                                  # [m, kmax], nearest first
        for k in ks:
            kk = min(k, kmax)
            l = lab[:, :kk]
            votes = torch.zeros(len(l), n_cls, device=device)
            votes.scatter_add_(1, l, torch.ones_like(l, dtype=torch.float32))
            # tie-break: small bonus that decreases with neighbour rank
            bonus = torch.zeros_like(votes)
            w = torch.linspace(0.5, 0.1, kk, device=device)[None, :].expand(len(l), kk)
            bonus.scatter_reduce_(1, l, w, reduce="amax")
            out[k].append((votes + bonus).argmax(1).cpu().numpy())
    return {k: np.concatenate(v) if v else np.zeros(0, int) for k, v in out.items()}


# ------------------------------------------------------------------ linear probe (least squares)
@torch.no_grad()
def linear_fit(Xtr, ytr, device="cpu", chunk=65536):
    """Min-norm least squares of one-vs-rest {-1, +1} targets on [X, 1]. Returns (W, classes)."""
    classes = np.unique(ytr)
    n, d = Xtr.shape
    yi = torch.as_tensor(np.searchsorted(classes, ytr), device=device)
    if n >= d + 1:                                        # normal equations, accumulated
        G = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=device)
        R = torch.zeros(d + 1, len(classes), dtype=torch.float64, device=device)
        for lo in range(0, n, chunk):
            x = torch.as_tensor(Xtr[lo:lo + chunk], dtype=torch.float64, device=device)
            x = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64, device=device)], 1)
            t = -torch.ones(len(x), len(classes), dtype=torch.float64, device=device)
            t[torch.arange(len(x), device=device), yi[lo:lo + chunk]] = 1.0
            G += x.T @ x
            R += x.T @ t
        W = torch.linalg.pinv(G, hermitian=True) @ R
    else:                                                 # fewer samples than features: dual
        x = torch.as_tensor(Xtr, dtype=torch.float64, device=device)
        x = torch.cat([x, torch.ones(n, 1, dtype=torch.float64, device=device)], 1)
        t = -torch.ones(n, len(classes), dtype=torch.float64, device=device)
        t[torch.arange(n, device=device), yi] = 1.0
        W = x.T @ (torch.linalg.pinv(x @ x.T, hermitian=True) @ t)
    return W.float(), classes


@torch.no_grad()
def linear_scores(W, Xte, device="cpu", chunk=65536):
    out = []
    for lo in range(0, len(Xte), chunk):
        x = torch.as_tensor(Xte[lo:lo + chunk], dtype=torch.float32, device=device)
        out.append((x @ W[:-1] + W[-1]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, W.shape[1]), np.float32)


def linear_predict(Xtr, ytr, Xte, device="cpu"):
    W, classes = linear_fit(Xtr, ytr, device)
    return classes[linear_scores(W, Xte, device).argmax(1)]


RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
RIDGE_FIXED = 1.0


@torch.no_grad()
def ridge_predict(Xtr, ytr, Xte, device="cpu", grid=RIDGE_GRID, fixed=RIDGE_FIXED, chunk=65536):
    """Regularised counterpart of the least-squares probe for small label counts: one-vs-rest
    ridge regression on {-1, +1} targets, solved in the dual (n x n). The penalty is
    lambda = c * trace(K) / n with K the centred Gram matrix. c is chosen by closed-form
    leave-one-out error on the training labels only; when no class has two samples (1 label per
    class) leave-one-out says nothing about a class, so c = `fixed` is used.
    Returns (predicted class, c)."""
    classes = np.unique(ytr)
    X = torch.as_tensor(Xtr, dtype=torch.float64, device=device)
    n = len(X)
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    yi = torch.as_tensor(np.searchsorted(classes, ytr), device=device)
    T = -torch.ones(n, len(classes), dtype=torch.float64, device=device)
    T[torch.arange(n, device=device), yi] = 1.0
    t_mean = T.mean(0, keepdim=True)
    Tc = T - t_mean
    K = Xc @ Xc.T
    unit = (torch.trace(K) / n).clamp_min(1e-12)
    eye = torch.eye(n, dtype=torch.float64, device=device)
    c_best = fixed
    if np.bincount(np.searchsorted(classes, ytr)).max() >= 2:
        best = None
        for c in grid:
            inv = torch.linalg.inv(K + c * unit * eye)
            loo = (inv @ Tc) / torch.diagonal(inv)[:, None]      # leave-one-out residuals
            err = float((loo ** 2).mean())
            if best is None or err < best:
                best, c_best = err, c
    alpha = torch.linalg.solve(K + c_best * unit * eye, Tc)
    W = (Xc.T @ alpha).float()                                    # [d, classes]
    b = (t_mean - mu @ (Xc.T @ alpha)).float()
    out = []
    for lo in range(0, len(Xte), chunk):
        x = torch.as_tensor(Xte[lo:lo + chunk], dtype=torch.float32, device=device)
        out.append((x @ W + b).argmax(1).cpu().numpy())
    pred = np.concatenate(out) if out else np.zeros(0, int)
    return classes[pred], c_best


# ------------------------------------------------------------------ logistic regression
def logreg_fit(Xtr, ytr, C=1.0, device="cpu", max_iter=300, seed=0):
    """Multinomial logistic regression minimising scikit-learn's objective
    sum(CE) + ||W||^2 / (2C) (intercept unpenalised), full batch L-BFGS."""
    torch.manual_seed(seed)
    classes = np.unique(ytr)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    y = torch.as_tensor(np.searchsorted(classes, ytr), dtype=torch.long, device=device)
    n, d = X.shape
    W = torch.zeros(d, len(classes), device=device, requires_grad=True)
    b = torch.zeros(len(classes), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-10,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.cross_entropy(X @ W + b, y, reduction="sum")
                + 0.5 / C * (W * W).sum()) / n
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach(), classes


@torch.no_grad()
def affine_proba(W, b, X, device="cpu", chunk=65536):
    out = []
    for lo in range(0, len(X), chunk):
        x = torch.as_tensor(X[lo:lo + chunk], dtype=torch.float32, device=device)
        out.append((x @ W + b).softmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, W.shape[1]), np.float32)


# ------------------------------------------------------------------ MLP
class MLP(torch.nn.Sequential):
    def __init__(self, d, n_classes, hidden=(128, 64), dropout=0.1):
        layers, c = [], d
        for h in hidden:
            layers += [torch.nn.Linear(c, h, bias=False), torch.nn.BatchNorm1d(h),
                       torch.nn.ReLU(inplace=True), torch.nn.Dropout(dropout)]
            c = h
        super().__init__(*layers, torch.nn.Linear(c, n_classes))


@torch.no_grad()
def mlp_proba(model, X, device="cpu", chunk=65536):
    model.eval()
    out = []
    for lo in range(0, len(X), chunk):
        x = torch.as_tensor(X[lo:lo + chunk], dtype=torch.float32, device=device)
        out.append(model(x).softmax(1).cpu().numpy())
    return np.concatenate(out)


def mlp_fit(Xtr, ytr, Xva, yva, seed=0, device="cpu", epochs=30, batch=1024, lr=1e-3,
            weight_decay=1e-4, patience=6):
    """AdamW with cosine decay; the epoch with the lowest validation loss is kept."""
    torch.manual_seed(seed)
    classes = np.unique(ytr)
    X = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    y = torch.as_tensor(np.searchsorted(classes, ytr), dtype=torch.long, device=device)
    known = np.isin(yva, classes)
    Xv = torch.as_tensor(Xva[known], dtype=torch.float32, device=device)
    yv = torch.as_tensor(np.searchsorted(classes, yva[known]), dtype=torch.long, device=device)
    model = MLP(X.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * max(1, len(X) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=device).manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device, generator=g)
        for i in range(max(1, len(X) // batch)):
            j = perm[i * batch:(i + 1) * batch]
            if len(j) < 2:
                continue
            loss = torch.nn.functional.cross_entropy(model(X[j]), y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            v = (torch.nn.functional.cross_entropy(model(Xv), yv).item() if len(Xv)
                 else float(loss))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, classes


# ------------------------------------------------------------------ metrics
def class_metrics(y, pred, n_classes=11):
    """Mangrove IoU, binary (mangrove vs rest) balanced accuracy, 11-class balanced accuracy."""
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    t, p = y == MANGROVE, pred == MANGROVE
    tp, fp, fn, tn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum(), (~t & ~p).sum()
    out = dict(mangrove_iou=float(tp / max(tp + fp + fn, 1)))
    if t.any() and (~t).any():
        out["balanced_accuracy"] = float(0.5 * (tp / (tp + fn) + tn / (tn + fp)))
    else:
        out["balanced_accuracy"] = float("nan")
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (y - 1, pred - 1), 1)
    present = cm.sum(1) > 0
    out["balanced_accuracy_11class"] = float((np.diag(cm)[present] / cm.sum(1)[present]).mean())
    return out


def tuned_iou(val_t, val_p, test_t, test_p):
    """Mangrove IoU on test at the probability threshold that maximises validation IoU."""
    grid = np.round(np.linspace(0.02, 0.98, 97), 2)

    def iou(t, p, g):
        pred = p >= g
        return (t & pred).sum() / max((t | pred).sum(), 1)

    s = np.array([iou(val_t, val_p, g) for g in grid])
    best = np.flatnonzero(s >= s.max() - 1e-12)
    thr = grid[best[np.argmin(np.abs(grid[best] - 0.5))]]
    return float(iou(test_t, test_p, thr)), float(thr)
