"""Assert-based tests for src/pumpdet/gate.py. Run: uv run python tests/test_gate.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pumpdet import gate  # noqa: E402

rng = np.random.default_rng(0)
BANDS = np.arange(40)
PUMP = 15 * np.exp(-0.5 * ((BANDS - 16) / 2.0) ** 2) - 5 * (BANDS > 20)    # pump shape: a peak around band 16
OFF = 25 * np.exp(-BANDS / 4.0)                                             # off shape: smooth low-band roll-off


def windows(shape, level, n):
    s = shape - shape.mean()
    return (level + s + rng.normal(0, 1.0, (n, 61, 40))).astype(np.float32)


def data():
    """Like the train split: mostly pump running, a few running windows at off level (door slam + AGC), some off."""
    X = np.concatenate([windows(PUMP, -23, 300), windows(PUMP, -38, 5), windows(OFF, -38, 40)])
    return X, np.r_[np.zeros(305, bool), np.ones(40, bool)]


def test_fit_apply_and_json_roundtrip():
    X, off = data()
    p = gate.fit_gate(X, off)
    s, g = gate.apply_gate(p, X)
    assert (g == off).all() and ((s > 0) & (s < 1)).all()
    p2 = json.loads(json.dumps(p))                                          # plain JSON parameters
    assert np.allclose(gate.apply_gate(p2, X)[0], s)
    assert gate.gate_features(X[:3], p["template"]).shape == (3, 2)


def test_gain_drop_is_not_off_but_level_only_gate_is_fooled():
    X, off = data()
    door_dip = windows(PUMP, -38, 20)       # fresh windows: pump still running, microphone gain down 15 dB
    blocked = windows(PUMP + 3 * (BANDS < 8), -31, 20)   # finger on the inlet: quieter, shape slightly changed
    p = gate.fit_gate(X, off)
    assert not gate.apply_gate(p, door_dip)[1].any()
    assert not gate.apply_gate(p, blocked)[1].any()
    lvl = gate.fit_gate(X, off, features=("level",))
    assert lvl["features"] == ["level"] and gate.apply_gate(lvl, door_dip)[1].all()   # why the shape term is needed


def test_bad_input():
    X, off = data()
    for kw in [dict(is_off=np.zeros(len(X), bool)), dict(is_off=off, features=("loudness",))]:
        try:
            gate.fit_gate(X, **kw)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {kw}")


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
