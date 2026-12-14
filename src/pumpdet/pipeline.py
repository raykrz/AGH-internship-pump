"""Frozen detector of iteration 2 (notebook 08 writes it, notebook 09 loads it). Tested by tests/test_pipeline.py.

    thresholds_for_target(inner, fold_cal, target_fp)  08: re-choose c per outer fold from saved inner ratios
    final_threshold(fit, sessions, normal, target_fp)  08: the contract's "final refit reuses the same c rule"
    score_windows(det, X)                               08 sanity check and 09: (score, gate_score, gate) per window
    sha256_file / notebook_sha256 / verify_manifest     frozen-manifest hashes; 09 refuses to run on a mismatch

The frozen detector `det` is the plain dict saved as models/v2/detector.json.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import calib, features, gate

# The authorisation cell of notebook 09: exactly these two lines, values free (the owner flips them).
FLAG_CELL = re.compile(r"\AAUTHORISED_BY_OWNER = (True|False)[^\n]*\nDRY_RUN = (True|False)[^\n]*\Z")


def thresholds_for_target(inner: pd.DataFrame, fold_cal: pd.DataFrame, target_fp: float) -> dict:
    """{outer_session: (c, threshold)} with c = choose_c(that fold's inner ratios, target_fp) and
    threshold = c x that fold's saved train_median (no refit). Both tables are for one scorer."""
    out = {}
    for _, f in fold_cal.iterrows():
        r = inner.loc[inner["outer_session"] == f["outer_session"], "ratio"]
        c = calib.choose_c(r, target_fp)
        out[f["outer_session"]] = (c, c * f["train_median"])
    return out


def final_threshold(fit: calib.Fit, sessions, normal_mask, target_fp: float, fit_mask=None) -> dict:
    """LOSO over ALL sessions -> c; final fit on all rows -> threshold = c x median(own training-normal scores).

    Same rule as calib.nested_fold, with no outer session left out: each session's normal windows are
    scored by a model fitted on the other sessions, divided by that model's own training-normal median.
    """
    s = np.asarray(sessions)
    normal = np.asarray(normal_mask, bool)
    fitm = normal if fit_mask is None else np.asarray(fit_mask, bool)
    inner = []
    for held, tr, te in calib.loso_splits(s):
        scorer = fit(tr[fitm[tr]])
        med = np.median(scorer(tr[normal[tr]]))
        te_n = te[normal[te]]
        inner.append(pd.DataFrame({"held_out": held, "row": te_n, "ratio": scorer(te_n) / med, "median": med}))
    inner = pd.concat(inner, ignore_index=True)
    c = calib.choose_c(inner["ratio"], target_fp)
    rows = np.arange(s.size)
    final = fit(rows[fitm])
    med = float(np.median(final(rows[normal])))
    return {"c": c, "train_median": med, "threshold": c * med, "scorer": final, "inner": inner,
            "inner_fp": float((inner["ratio"] > c).mean()), "n_fit": int(fitm.sum()), "n_calib": len(inner)}


def mahalanobis(F, mu, precision) -> np.ndarray:
    """Squared Mahalanobis distance of every row of F."""
    d = np.asarray(F, np.float64) - np.asarray(mu, np.float64)
    return np.einsum("ij,jk,ik->i", d, np.asarray(precision, np.float64), d)


def score_windows(det: dict, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen detector on (N, 61, 40) v1 log-mel windows -> (score, gate_score, gate)."""
    # shortcut: only the Mahalanobis family (E1/E2/E3) is frozen; add a branch if 08 ever selects another family
    if det["family"] != "mahalanobis":
        raise NotImplementedError(f"family {det['family']!r}")
    X = np.asarray(X, np.float32)          # features are computed on float32 windows, as in notebooks 05-07
    score = mahalanobis(features.FEATURES[det["feature_set"]](X).astype(np.float64), det["mu"], det["precision"])
    gs, g = gate.apply_gate(det["gate"], X)
    return score, gs, g


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def notebook_sha256(path, skip_flag_cell: bool = False) -> str:
    """Hash of a notebook's cell types and sources only, so running it (outputs, counts) does not change it.

    skip_flag_cell: leave out the first code cell (notebook 09's authorisation flags), which must then
    match FLAG_CELL exactly; the owner may flip the flags without breaking the hash, nothing else.
    """
    cells = [(c["cell_type"], "".join(c["source"])) for c in json.loads(Path(path).read_text())["cells"]]
    if skip_flag_cell:
        first = next(i for i, (t, _) in enumerate(cells) if t == "code")
        if not FLAG_CELL.match(cells[first][1]):
            raise ValueError("the first code cell must be exactly the AUTHORISED_BY_OWNER / DRY_RUN lines")
        cells.pop(first)
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()


def verify_manifest(manifest: dict, root) -> list[str]:
    """Recompute every hash of manifest["sha256"] ({relative path: hex}); raise on any mismatch."""
    root, bad = Path(root), []
    for rel, want in manifest["sha256"].items():
        p = root / rel
        if not p.exists():
            bad.append(f"missing: {rel}")
            continue
        got = notebook_sha256(p, skip_flag_cell=rel in manifest.get("flag_cell_skipped", [])) \
            if rel.endswith(".ipynb") else sha256_file(p)
        if got != want:
            bad.append(f"changed: {rel}")
    if bad:
        raise RuntimeError("frozen manifest does not verify; refusing to run:\n  " + "\n  ".join(bad))
    return sorted(manifest["sha256"])
