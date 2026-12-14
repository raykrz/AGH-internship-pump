"""Assert-based tests for src/pumpdet/pipeline.py. Run: uv run python tests/test_pipeline.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pumpdet import calib, features, gate, pipeline  # noqa: E402

rng = np.random.default_rng(0)


def toy():
    sess = np.repeat([f"S{i}" for i in range(1, 5)], 50)
    x = rng.normal(size=sess.size) + np.repeat([0.0, 0.3, -0.2, 0.5], 50)
    normal = np.ones(sess.size, bool)
    normal[::10] = False
    return sess, x, normal


def test_thresholds_for_target_matches_choose_c():
    inner = pd.DataFrame({"outer_session": np.repeat(["S1", "S2"], 200), "ratio": rng.gamma(2, 1, 400)})
    fc = pd.DataFrame({"outer_session": ["S1", "S2"], "train_median": [2.0, 3.0]})
    t = pipeline.thresholds_for_target(inner, fc, 0.01)
    for s, med in [("S1", 2.0), ("S2", 3.0)]:
        c = calib.choose_c(inner.loc[inner["outer_session"] == s, "ratio"], 0.01)
        assert t[s] == (c, c * med)
    assert t["S1"][0] >= pipeline.thresholds_for_target(inner, fc, 0.05)["S1"][0]   # lower target -> higher c


def test_final_threshold_never_scores_a_session_with_its_own_fit():
    sess, x, normal = toy()
    fits = []

    def fit(idx):
        fits.append(idx)
        mu = x[idx].mean()
        return lambda j: np.abs(x[j] - mu) + 1.0
    r = pipeline.final_threshold(fit, sess, normal, 0.02)
    assert len(fits) == 5                                                   # 4 LOSO fits + the final one
    for held, f in zip(sorted(set(sess)), fits[:4]):
        assert held not in set(sess[f]) and normal[f].all()
        assert set(sess[r["inner"].loc[r["inner"]["held_out"] == held, "row"]]) == {held}
    assert len(fits[-1]) == normal.sum() and normal[r["inner"]["row"]].all()
    assert r["c"] == calib.choose_c(r["inner"]["ratio"], 0.02) and r["threshold"] == r["c"] * r["train_median"]
    assert r["inner_fp"] <= 0.02


def test_score_windows_mahalanobis_and_gate():
    X = rng.normal(-25, 1, (30, 61, 40)).astype(np.float32)
    off = np.zeros(30, bool); off[:5] = True
    X[off] -= 12
    F = features.meanstd(X).astype(np.float64)
    det = {"family": "mahalanobis", "feature_set": "v1", "mu": F.mean(0).tolist(), "precision": np.eye(80).tolist(),
           "gate": gate.fit_gate(X, off)}
    det = json.loads(json.dumps(det))
    s, gs, g = pipeline.score_windows(det, X)
    assert np.allclose(s, ((F - F.mean(0)) ** 2).sum(1)) and (g == off).all()
    try:
        pipeline.score_windows({**det, "family": "logistic"}, X)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("other families must not be scored silently")


def _nb(path, flags="AUTHORISED_BY_OWNER = False  # note\nDRY_RUN = True", outputs=None):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# title"]},
             {"cell_type": "code", "metadata": {}, "source": [flags], "outputs": [], "execution_count": None},
             {"cell_type": "code", "metadata": {}, "source": ["x = 1"], "outputs": outputs or [], "execution_count": 3}]
    Path(path).write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))


def test_hashes_and_manifest():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _nb(d / "a.ipynb")
        h = pipeline.notebook_sha256(d / "a.ipynb", skip_flag_cell=True)
        _nb(d / "a.ipynb", outputs=[{"output_type": "stream", "name": "stdout", "text": ["1"]}])
        assert pipeline.notebook_sha256(d / "a.ipynb", skip_flag_cell=True) == h          # outputs do not count
        _nb(d / "a.ipynb", flags="AUTHORISED_BY_OWNER = True\nDRY_RUN = False")
        assert pipeline.notebook_sha256(d / "a.ipynb", skip_flag_cell=True) == h          # the owner may flip the flags
        assert pipeline.notebook_sha256(d / "a.ipynb") != h
        _nb(d / "a.ipynb", flags="AUTHORISED_BY_OWNER = True\nDRY_RUN = False\nprint('more code')")
        try:
            pipeline.notebook_sha256(d / "a.ipynb", skip_flag_cell=True)
        except ValueError:
            pass
        else:
            raise AssertionError("extra code in the flag cell must be refused")
        _nb(d / "a.ipynb")
        (d / "p.json").write_text("{}")
        m = {"sha256": {"a.ipynb": h, "p.json": pipeline.sha256_file(d / "p.json")}, "flag_cell_skipped": ["a.ipynb"]}
        assert pipeline.verify_manifest(m, d) == ["a.ipynb", "p.json"]
        (d / "p.json").write_text('{"threshold": 1}')
        try:
            pipeline.verify_manifest(m, d)
        except RuntimeError as e:
            assert "changed: p.json" in str(e)
        else:
            raise AssertionError("a changed file must be refused")


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
