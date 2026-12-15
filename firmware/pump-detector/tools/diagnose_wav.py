"""Why does the detector call this clip abnormal? Compares a new WAV with the training normal sound.

Runs the board's own detector code (host_test/check_dsp) on the WAV, then shows which frequency bands
differ from the training-normal windows (train split only).
Run from the repository root:  uv run python firmware/pump-detector/tools/diagnose_wav.py <file.wav>
"""
import subprocess, sys
from pathlib import Path
import librosa, numpy as np, pandas as pd

FW = Path(__file__).resolve().parents[1]
GIT = FW.parents[1]
exe = FW / "host_test/check_dsp"
if not exe.exists():
    subprocess.run(["clang++", "-O2", "-std=c++17", "-o", str(exe), str(FW / "host_test/check_dsp.cpp")], check=True)
out = subprocess.run([str(exe), sys.argv[1]], capture_output=True, text=True, check=True).stdout
rows = np.array([[float(v) for v in line.split(",")] for line in out.strip().splitlines()])
mel = rows[:, 6:].reshape(-1, 61, 40)
print(f"{len(rows)} windows: score median {np.median(rows[:, 1]):.0f} (limit 711; training normal median 71), "
      f"above limit {np.mean(rows[:, 1] > 711):.0%}, level {mel.mean():.1f} dB")

meta = pd.read_csv(GIT / "features/windows_train.csv")
assert (meta.split == "train").all()
Xn = np.load(GIT / "features/windows_train.npz")["X"][(meta.target == "normal").values]
ref_mean, ref_sd = Xn.mean(axis=(0, 1)), Xn.mean(axis=1).std(axis=0)
new_mean = mel.mean(axis=(0, 1))
hz = librosa.mel_frequencies(n_mels=42, fmin=50, fmax=8000, htk=False)[1:-1]
z = (new_mean - ref_mean) / ref_sd
print("\nband  centre Hz   training dB   this clip dB   difference   (in training spreads)")
for m in np.argsort(-np.abs(z))[:12]:
    print(f"{m:4d}  {hz[m]:9.0f}   {ref_mean[m]:11.1f}   {new_mean[m]:12.1f}   {new_mean[m] - ref_mean[m]:+10.1f}   {z[m]:+8.1f}")
print("\nshape only (overall loudness removed):",
      f"max |difference| {np.abs((new_mean - new_mean.mean()) - (ref_mean - ref_mean.mean())).max():.1f} dB")
