"""Assert-based tests for src/pumpdet/supervised.py. Run: uv run python tests/test_supervised.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pumpdet import supervised as sv  # noqa: E402


def test_classes():
    y = sv.classes(["off", "normal", "sham", "distractor", "anomaly", "ignore"])
    assert y.tolist() == [0, 1, 1, 1, 2, -1]


def test_trial_weights():
    # class 1: clip a has 6 windows, clip b 2; class 2: clip b 3 windows; class 0: clip c 1 window
    y = np.array([1] * 6 + [1] * 2 + [2] * 3 + [0])
    clip = np.array(["a"] * 6 + ["b"] * 2 + ["b"] * 3 + ["c"])
    w = sv.trial_weights(y, clip)
    assert np.isclose(w.mean(), 1.0)
    for k in (0, 1, 2):                                   # every class has the same total weight
        assert np.isclose(w[y == k].sum(), len(y) / 3)
    assert np.isclose(w[:6].sum(), w[6:8].sum())          # both clips count equally within class 1
    assert np.allclose(w[:6], w[0]) and np.allclose(w[8:11], w[8])


def synthetic(seed=0, n_sessions=4):
    rng = np.random.default_rng(seed)
    F, y, clip, s = [], [], [], []
    for si in range(n_sessions):
        for k, centre in enumerate([-3.0, 0.0, 3.0]):
            for ci in range(2):
                n = 10 if k == 1 else 5
                F.append(rng.normal(centre, 1.0, size=(n, 4)) + rng.normal(0, 0.2, size=4))
                y += [k] * n
                clip += [f"S{si}_{k}_{ci}"] * n
                s += [f"S{si}"] * n
    F.append(rng.normal(size=(3, 4)))                     # three `ignore` rows: never trained on
    y += [-1] * 3; clip += ["ign"] * 3; s += ["S0"] * 3
    return np.vstack(F), np.array(y), np.array(clip), np.array(s)


def test_fit_supervised():
    F, y, clip, s = synthetic()
    model, info = sv.fit_supervised(F, y, clip, s, grid=(0.01, 1.0))
    assert info["C"] in (0.01, 1.0) and len(info["table"]) == 2
    assert info["rows"].size == (y >= 0).sum() and info["oof_proba"].shape == (info["rows"].size, 3)
    P = model.predict_proba(F)
    assert P.shape == (len(F), 3) and np.allclose(P.sum(axis=1), 1)
    keep = y >= 0
    assert (P[keep].argmax(axis=1) == y[keep]).mean() > 0.9
    assert sv.n_params(model) == 2 * 4 + 3 * 4 + 3       # scaler mean + scale, 3x4 weights, 3 biases
    # same fit twice -> same model (deterministic)
    m2, _ = sv.fit_supervised(F, y, clip, s, grid=(info["C"],))
    assert np.allclose(m2.predict_proba(F), P)
    # an MLP with a fixed seed is deterministic too
    a = sv.fit_model(F, y, clip, 1.0, hidden=(8,)).predict_proba(F)
    b = sv.fit_model(F, y, clip, 1.0, hidden=(8,)).predict_proba(F)
    assert np.allclose(a, b)


def test_needs_three_classes():
    F, y, clip, _ = synthetic()
    try:
        sv.fit_model(F[y != 0], y[y != 0], clip[y != 0], 1.0)
    except ValueError:
        return
    raise AssertionError("fit without the 'nothing' class must fail")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("supervised ok")
