"""Checks the board's detector code (detector_dsp.h, compiled for the Mac) against Python's frozen pipeline.

For a few train clips it compares the log-mel windows with features/windows_train.npz and the scores and
gate with results/v2/08/frozen_train_window_scores.csv. Train data only; the test split is never opened.
Run from the repository root:  uv run python firmware/pump-detector/host_test/compare.py
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
GIT = HERE.parents[2]
exe = HERE / "check_dsp"
subprocess.run(["clang++", "-O2", "-std=c++17", "-o", str(exe), str(HERE / "check_dsp.cpp")], check=True)

meta = pd.read_csv(GIT / "features/windows_train.csv")
assert (meta.split == "train").all()
X = np.load(GIT / "features/windows_train.npz")["X"]
frozen = pd.read_csv(GIT / "results/v2/08/frozen_train_window_scores.csv")
files = ["train/normal/S1_normal_001.wav", "train/inlet1/S2_inlet1_001.wav", "train/off/S4_off_001.wav",
         "train/door/S5_door_001.wav", "train/sham_outlet/S6_sham_outlet_001.wav"]
worst = dict(mel=0.0, score_rel=0.0)
bad = 0
for f in files:
    if not (meta.file == f).any():
        f = meta.file[meta.file.str.startswith(f.rsplit("/", 1)[0] + "/")].iloc[0]   # same label, first one in train
    out = subprocess.run([str(exe), str(GIT / "dataset" / f)], capture_output=True, text=True, check=True).stdout
    rows = np.array([[float(v) for v in line.split(",")] for line in out.strip().splitlines()])
    m = meta.index[meta.file == f]
    fz = frozen[frozen.file == f].sort_values("end_s")
    assert len(rows) == len(m) == len(fz), (f, len(rows), len(m), len(fz))
    assert np.allclose(rows[:, 0], meta.end_s[m]), f
    mel = rows[:, 6:].reshape(-1, 61, 40)
    dmel = np.abs(mel - X[m]).max()
    rel = np.abs(rows[:, 1] - fz.score.values) / fz.score.values
    gate_diff = int((rows[:, 3].astype(bool) != fz.gate.values).sum())
    thr = 710.7983221903348
    dec_diff = int(((rows[:, 1] > thr) & ~rows[:, 3].astype(bool) != (fz.score.values > thr) & ~fz.gate.values).sum())
    bad += gate_diff + dec_diff
    worst["mel"] = max(worst["mel"], dmel); worst["score_rel"] = max(worst["score_rel"], rel.max())
    print(f"{f:45s} windows {len(rows):3d}  max mel diff {dmel:.4f} dB  max score diff {rel.max():.2e}  "
          f"gate diffs {gate_diff}  decision diffs {dec_diff}  alarms {int(rows[:, 5].sum())}")
ok = worst["mel"] < 0.05 and worst["score_rel"] < 1e-3 and bad == 0
print("PASS" if ok else "FAIL", worst)
sys.exit(0 if ok else 1)
