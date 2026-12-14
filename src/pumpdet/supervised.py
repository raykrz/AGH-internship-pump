"""Supervised window classifier of iteration 2 (E4 / E5 / E6, PLAN.md "Experiments").

Three classes: nothing (pump off) / normal (normal, sham, door) / blocked (inlet or outlet blocked).
Model = StandardScaler + L2 logistic regression (or a tiny MLP), trained with per-trial weights.
The regularisation C is chosen by leave-one-session-out over the sessions of the rows it is given,
so a caller that passes only training sessions never lets a held-out session choose C.

Used by notebooks/07_supervised_models.ipynb and by the final refit in notebook 08.
Tested by tests/test_supervised.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ("nothing", "normal", "blocked")
NOTHING, NORMAL, BLOCKED = 0, 1, 2
CLASS_OF_TARGET = {"off": NOTHING, "normal": NORMAL, "sham": NORMAL, "distractor": NORMAL, "anomaly": BLOCKED}
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
SEED = 42


def classes(target) -> np.ndarray:
    """Window `target` -> class id; `ignore` (and anything else) -> -1 (never trained on)."""
    return np.array([CLASS_OF_TARGET.get(t, -1) for t in target], dtype=int)


def trial_weights(y, clip) -> np.ndarray:
    """Sample weights: every clip has the same total weight within its class, every class the same
    total weight, mean weight 1. A clip with windows in two classes (a trial: normal before/after the
    cue, blocked during it) is one unit in each class."""
    y, clip = np.asarray(y), np.asarray(clip)
    w = np.zeros(y.size)
    present = np.unique(y)
    for k in present:
        m = y == k
        n_clips = np.unique(clip[m]).size
        _, inv, cnt = np.unique(clip[m], return_inverse=True, return_counts=True)
        w[m] = 1.0 / cnt[inv] / n_clips
    return w * y.size / present.size


def make_model(C: float, hidden: tuple | None = None, seed: int = SEED):
    """Standardise, then L2 logistic regression (hidden=None) or an MLP with the same L2 strength.

    LogisticRegression(alpha) minimises sum(w * loss) + alpha/2 |W|^2 with alpha = 1/C (sklearn >= 1.10);
    MLPClassifier minimises mean loss + alpha/(2n) |W|^2, the same objective up to the factor n.
    """
    if hidden is None:
        clf = LogisticRegression(alpha=1.0 / C, l1_ratio=0.0, solver="lbfgs", max_iter=5000, tol=1e-6)
    else:
        # full-batch L-BFGS: deterministic for a fixed seed, no validation split, no early stopping
        clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1.0 / C, solver="lbfgs", max_iter=2000,
                            early_stopping=False, random_state=seed, tol=1e-6)
    return make_pipeline(StandardScaler(), clf)


def fit_model(F, y, clip, C: float, hidden: tuple | None = None, seed: int = SEED):
    """Fit on rows with class >= 0, weighted by `trial_weights`. Needs all three classes."""
    keep = np.asarray(y) >= 0
    F, y, clip = np.asarray(F)[keep], np.asarray(y)[keep], np.asarray(clip)[keep]
    if set(np.unique(y)) != {NOTHING, NORMAL, BLOCKED}:
        raise ValueError(f"need all three classes to fit, got {sorted(set(np.unique(y)))}")
    m = make_model(C, hidden, seed)
    m.fit(F, y, **{m.steps[-1][0] + "__sample_weight": trial_weights(y, clip)})
    return m


def select_C(F, y, clip, sessions, grid=C_GRID, hidden: tuple | None = None, seed: int = SEED):
    """Leave-one-session-out over the sessions present in these rows; pick the C with the lowest
    pooled out-of-fold weighted log-loss (ties -> the smaller C, i.e. stronger regularisation).

    Returns (best C, table with one row per C, out-of-fold probabilities (N, 3) at the best C).
    """
    F, y, clip, s = np.asarray(F), np.asarray(y), np.asarray(clip), np.asarray(sessions)
    keep = y >= 0
    F, y, clip, s = F[keep], y[keep], clip[keep], s[keep]
    w = trial_weights(y, clip)
    rows, probs = [], {}
    for C in sorted(grid):
        P = np.full((y.size, 3), np.nan)
        for held in np.unique(s):
            te = s == held
            P[te] = fit_model(F[~te], y[~te], clip[~te], C, hidden, seed).predict_proba(F[te])
        pred = P.argmax(axis=1)
        recalls = [np.mean(pred[y == k] == k) for k in (NOTHING, NORMAL, BLOCKED)]
        rows.append({"C": C, "oof_logloss": log_loss(y, P, sample_weight=w, labels=[0, 1, 2]),
                     "oof_bal_acc": float(np.mean(recalls))})
        probs[C] = P
    table = pd.DataFrame(rows)
    best = float(table.loc[table["oof_logloss"].idxmin(), "C"])   # idxmin takes the first (smallest C) on ties
    return best, table, probs[best]


def fit_supervised(F, y, clip, sessions, grid=C_GRID, hidden: tuple | None = None, seed: int = SEED):
    """Choose C by inner LOSO over these rows' sessions, then refit on all of them.
    Returns (model, info) with info = {"C", "table", "oof_proba", "rows"} (rows = positions used)."""
    y = np.asarray(y)
    rows = np.flatnonzero(y >= 0)
    if len(grid) == 1:
        C, table, oof = float(grid[0]), None, None
    else:
        C, table, oof = select_C(np.asarray(F)[rows], y[rows], np.asarray(clip)[rows], np.asarray(sessions)[rows],
                                 grid, hidden, seed)
    model = fit_model(np.asarray(F)[rows], y[rows], np.asarray(clip)[rows], C, hidden, seed)
    return model, {"C": C, "table": table, "oof_proba": oof, "rows": rows}


def n_params(model) -> int:
    """Trainable numbers of the classifier plus the scaler's mean and scale."""
    sc, clf = model.steps[0][1], model.steps[-1][1]
    n = sc.mean_.size + sc.scale_.size
    if isinstance(clf, LogisticRegression):
        return n + clf.coef_.size + clf.intercept_.size
    return n + sum(a.size for a in clf.coefs_) + sum(b.size for b in clf.intercepts_)
