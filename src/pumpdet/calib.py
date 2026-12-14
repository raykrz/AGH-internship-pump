"""Threshold rule and nested leave-one-session-out (LOSO) helpers, PLAN.md "Folds" and "Threshold rule".

threshold = c x median(score of the scorer's own training-normal windows).
c is chosen on pooled inner out-of-fold normal-window scores, each divided by the median of the
inner fit that scored it, so that at most `target_fp` of them lie strictly above c.

Generic model interface (any scorer, any features):
    fit(train_idx) -> scorer          train_idx = row positions the model may learn from
    scorer(idx)    -> 1-D scores      for row positions idx, higher = more abnormal
Rows are positions into whatever arrays the caller holds (X, features, the window table).
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
import pandas as pd

Scorer = Callable[[np.ndarray], np.ndarray]
Fit = Callable[[np.ndarray], Scorer]


def threshold_from_c(c: float, train_normal_scores) -> float:
    """The threshold rule: c x median(own training-normal scores)."""
    return float(c * np.median(np.asarray(train_normal_scores, float)))


def choose_c(ratios, target_fp: float = 0.01) -> float:
    """Smallest data value c with at most floor(target_fp x N) ratios strictly above it.

    Conservative reading of "target_fp of them lie above": the share above is <= target_fp.
    """
    r = np.sort(np.asarray(ratios, float))
    if r.size == 0 or np.isnan(r).any():
        raise ValueError("need a non-empty set of ratios without NaN")
    if not 0 <= target_fp < 1:
        raise ValueError("target_fp must be in [0, 1)")
    allowed = int(np.floor(target_fp * r.size + 1e-9))
    return float(r[r.size - 1 - allowed])


def loso_splits(sessions, within=None) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-session-out over the rows in `within` (default: all rows).

    Yields (held_out_session, train_idx, test_idx), positions into `sessions`, sessions in sorted order.
    """
    s = np.asarray(sessions)
    rows = np.arange(s.size) if within is None else np.asarray(within)
    for held in sorted(np.unique(s[rows])):
        test = s[rows] == held
        yield held, rows[~test], rows[test]


def outer_folds(sessions) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Outer LOSO folds over all sessions: [(held_out, train_idx, test_idx), ...]."""
    return list(loso_splits(sessions))


def inner_folds(sessions, outer_train_idx) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Inner LOSO over the sessions of an outer fold's training rows only."""
    return list(loso_splits(sessions, within=outer_train_idx))


def nested_fold(fit: Fit, sessions, normal_mask, outer_session, target_fp: float = 0.01,
                fit_mask=None, verbose: bool = False) -> dict:
    """One outer fold: inner LOSO -> c, refit on all outer-training sessions, score the outer session.

    normal_mask: rows that count as training-normal (median and calibration).
    fit_mask:    rows passed to fit (default = normal_mask; e.g. all labelled rows for a classifier).
    The outer session is never passed to fit, never used for the median, never used to choose c.
    Returns c, train_median, threshold, the outer test rows and their scores, the final scorer and
    `inner` (DataFrame: inner_session, row, ratio) of the calibration ratios.
    """
    s = np.asarray(sessions)
    normal = np.asarray(normal_mask, bool)
    fitm = normal if fit_mask is None else np.asarray(fit_mask, bool)
    outer_train = np.flatnonzero(s != outer_session)
    outer_test = np.flatnonzero(s == outer_session)
    if outer_test.size == 0:
        raise ValueError(f"no rows for session {outer_session!r}")

    inner = []
    for held, tr, te in inner_folds(s, outer_train):
        scorer = fit(tr[fitm[tr]])
        med = np.median(scorer(tr[normal[tr]]))
        te_n = te[normal[te]]
        inner.append(pd.DataFrame({"inner_session": held, "row": te_n, "ratio": scorer(te_n) / med}))
        if verbose:
            print(f"  outer {outer_session} | inner held-out {held}: median {med:.4g}, {te_n.size} calibration rows")
    inner = pd.concat(inner, ignore_index=True)
    c = choose_c(inner["ratio"], target_fp)

    final = fit(outer_train[fitm[outer_train]])
    med = float(np.median(final(outer_train[normal[outer_train]])))
    return {"outer_session": outer_session, "c": c, "train_median": med, "threshold": c * med,
            "test_idx": outer_test, "test_scores": np.asarray(final(outer_test), float), "scorer": final,
            "inner": inner, "inner_fp": float((inner["ratio"] > c).mean()),
            "n_fit": int(fitm[outer_train].sum()), "n_calib": len(inner)}


def nested_loso(fit: Fit, sessions, normal_mask, target_fp: float = 0.01, fit_mask=None,
                verbose: bool = False) -> dict:
    """All outer folds. Returns per-row out-of-fold `scores`, `threshold`, `outer_fold` (arrays),
    a `folds` table (one row per outer fold) and the pooled `inner` calibration ratios."""
    s = np.asarray(sessions)
    scores, thr = np.full(s.size, np.nan), np.full(s.size, np.nan)
    fold_no = np.full(s.size, -1)
    folds, inner = [], []
    for i, (held, _, _) in enumerate(outer_folds(s)):
        r = nested_fold(fit, s, normal_mask, held, target_fp, fit_mask, verbose)
        scores[r["test_idx"]], thr[r["test_idx"]], fold_no[r["test_idx"]] = r["test_scores"], r["threshold"], i
        folds.append({k: r[k] for k in ["outer_session", "c", "train_median", "threshold", "inner_fp", "n_fit", "n_calib"]}
                     | {"outer_fold": i})
        inner.append(r["inner"].assign(outer_fold=i, outer_session=held))
        if verbose:
            print(f"outer {held}: c = {r['c']:.4g}, threshold = {r['threshold']:.4g}")
    return {"scores": scores, "threshold": thr, "outer_fold": fold_no,
            "folds": pd.DataFrame(folds), "inner": pd.concat(inner, ignore_index=True)}
