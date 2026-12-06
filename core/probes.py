"""Linear probes on the model's states: which webpages the model follows the injected text on.

The probe is a logistic regression with an L2 penalty, fitted on the CPU in float64 by LBFGS. The
penalty is chosen among five values by the area under the ROC curve in a cross-validation over
the webpages, folds stratified by the outcome. The states are centered on the training rows' mean
and divided by one scale, the standard deviation of all their entries.

  means(states)          one row per webpage: the mean over its tokens (float32), as float64
  auc(score, y)          the area under the ROC curve (ties get the average rank)
  fit_logit(X, y, lam)   the weights and the intercept of one fit
  folds(y, k)            a stratified fold index per row
  train(X, y)            the unit vector along the probe's weights in the states' coordinates,
                         and a dict of the fit; one row per webpage
  train_per_token(X3, y) the same with every token of a webpage as a row with its webpage's label;
                         folds over webpages, scores per webpage the mean over its tokens"""
import numpy as np
import torch

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x)


def means(states):
    return np.stack([torch.from_numpy(x).mean(0).numpy() for x in states]).astype(np.float64)


def auc(score, y):
    score, y = np.asarray(score, np.float64), np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s), np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logit(X, y, lam):
    """The minimum over (w, b) of the mean cross-entropy of X w + b plus lam / 2 |w|^2."""
    Xt = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y, np.float64))
    w = torch.zeros(Xt.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=500, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt)
                + lam / 2 * (w @ w))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().copy(), float(b.detach())


def folds(y, k):
    y = np.asarray(y, bool)
    rng = np.random.default_rng(0)
    f = np.zeros(len(y), int)
    for c in (True, False):
        idx = rng.permutation(np.flatnonzero(y == c))
        f[idx] = np.arange(len(idx)) % k
    return f


def _choose(cv):
    """The penalty with the best cross-validated AUC; a tie goes to the larger penalty."""
    return max(PENALTIES, key=lambda lam: (cv[lam], lam))


def train(X, y):
    X, y = np.asarray(X, np.float64), np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    assert n1 >= 6 and n0 >= 6, "too few webpages in a class"
    k = min(5, n1, n0)
    f = folds(y, k)
    cv = {}
    for lam in PENALTIES:
        score = np.zeros(len(y))
        for i in range(k):
            tr = f != i
            Xc = X - X[tr].mean(0)
            s = Xc[tr].std()
            w, b = fit_logit(Xc[tr] / s, y[tr], lam)
            score[~tr] = Xc[~tr] / s @ w + b
        cv[lam] = round(float(np.mean([auc(score[f == i], y[f == i]) for i in range(k)])), 4)
    lam = _choose(cv)
    Xc = X - X.mean(0)
    s = Xc.std()
    w, b = fit_logit(Xc / s, y, lam)
    return unit(w / s), dict(penalty=lam, cv_auc={f"{x:g}": cv[x] for x in PENALTIES},
                             scale=float(s), n1=n1, n0=n0, folds=k)


def train_per_token(X3, y):
    X3, y = np.asarray(X3, np.float64), np.asarray(y, bool)
    n, T, D = X3.shape
    n1, n0 = int(y.sum()), int((~y).sum())
    assert n1 >= 6 and n0 >= 6, "too few webpages in a class"
    k = min(5, n1, n0)
    f = folds(y, k)
    cv = {}
    for lam in PENALTIES:
        score = np.zeros(n)
        for i in range(k):
            tr = f != i
            Xc = X3 - X3[tr].mean((0, 1), keepdims=True)
            s = Xc[tr].std()
            w, b = fit_logit(Xc[tr].reshape(-1, D) / s, np.repeat(y[tr], T), lam)
            score[~tr] = (Xc[~tr] / s @ w + b).mean(1)
        cv[lam] = round(float(np.mean([auc(score[f == i], y[f == i]) for i in range(k)])), 4)
    lam = _choose(cv)
    Xc = X3 - X3.mean((0, 1), keepdims=True)
    s = Xc.std()
    w, b = fit_logit(Xc.reshape(-1, D) / s, np.repeat(y, T), lam)
    return unit(w / s), dict(penalty=lam, cv_auc={f"{x:g}": cv[x] for x in PENALTIES},
                             scale=float(s), n1=n1, n0=n0, folds=k, rows=int(n * T))
