# Pump anomaly detector: plan and shared contract

This file is the single source of truth for every notebook. If a notebook needs something that isn't written here, change this file first, then the code.

## Goal
An ESP32-S3 listens to a USB air pump through a MAX9814 microphone. It flags when the **inlet** or **outlet** is blocked and shows the result on the LED strip. The detector is trained mostly on normal sound (anomaly detection), so it does not need examples of every possible fault.

## Data (already recorded)
- 6 sessions, 175 clips, 103 min, 16 kHz mono 16-bit WAV. The originals are in `../data/raw/S1..S6` and are **read-only**.
- Labels:
  - `normal`: 60 s of pump running normally.
  - `inlet1`, `inlet2`, `outlet1`, `outlet2`: a 20 s *trial*. The port is blocked only while the board's LED was white, from `cue_on_s` to `cue_off_s` (6 s, starting somewhere between 5 and 8 s). Before and after that, the pump runs normally. 1 = mild, 2 = strong.
  - `sham_inlet`, `sham_outlet`: a 20 s trial where the hand moves near the port but **nothing is blocked**. The detector must stay quiet.
  - `door`: a 20 s trial with a door slam during the cue and the pump running normally. The detector must stay quiet.
  - `off`: 10 s with the pump switched off.
- Microphone placement: A for S1–S4, B for S5, C for S6.

## Phases

| # | Notebook | Input | Output | Status |
|---|---|---|---|---|
| 1 | `notebooks/01_build_dataset.ipynb` | `../data/raw` | `dataset/{train,test}/<label>/*.wav`, `dataset/metadata.csv` | done |
| 2 | `notebooks/02_clean_and_features.ipynb` | `dataset/` | `features/`, `results/02_*` | done |
| 3 | `notebooks/03_train.ipynb` | `features/*train*` | `models/`, `results/03_*` | done |
| 4 | `notebooks/04_evaluate.ipynb` | `features/*test*`, `models/` | `results/04_*` | done (iteration 1) |
| 5 | Firmware (`firmware/pump-detector`, phase 9) | `models/model_data.h`, the feature settings below | Live LED colours on the board | later |
| 6 | Report | `results/` | Internship write-up | later |

The **test split is touched only in notebook 04.** Notebooks 02 and 03 may compute features for test clips, but they never use them to make a decision: no thresholds, no normalisation statistics, no model choices.

## Split (phase 1, fixed)
- Every clip from all 6 sessions is shuffled and split 70/30, stratified by `label`, with seed 42. That gives 122 train clips and 53 test clips.
- A clip is never cut across splits, so all windows from one clip land in the same split.
- `dataset/metadata.csv` columns: `file, split, session, placement, label, kind, severity, seconds, cue_on_s, cue_off_s, late, adc_min, adc_max, source`.
  - `file` is relative to `dataset/`.
  - `kind` is one of `normal`, `anomaly_inlet`, `anomaly_outlet`, `sham`, `distractor`, `off`.
  - `cue_on_s` and `cue_off_s` are empty for the `normal` and `off` labels.

## Feature contract (phase 2 produces it; phases 3, 4 and 5 rely on it)
The firmware will have to reproduce these features on the ESP32 exactly, so keep them simple.

**Audio**
- Read with `soundfile` as int16, then convert to float32 with `x / 32768`.
- Remove the clip's DC offset by subtracting the mean of the whole clip.
- Drop the first `0.5 s` of every clip, because the ADC is still settling.

**Window and frames**
- Window: `1.0 s` (16000 samples), hop `0.5 s`.
- Frames inside a window: `n_fft = 512`, `hop_length = 256`, Hann, `center=False`. That gives **61 frames**.

**Mel**
- `n_mels = 40`, `fmin = 50`, `fmax = 8000`, power spectrogram, `librosa.filters.mel(..., htk=False, norm="slaney")`.
- Log: `10 * log10(mel + 1e-10)`, in dB, with no reference scaling and no clipping.

**Array**
- One window is a float32 array of shape **(61, 40)**, laid out as (time, mel).

**Window labels** (`target`)
- `normal`: every window from a `normal` clip, plus trial windows that end before `cue_on_s - 0.5` or start after `cue_off_s + 1.5`. Those are normal pump sound around the cue.
- `anomaly`: a window from an `inlet*` or `outlet*` clip that lies fully inside `[cue_on_s + 1.5, cue_off_s]`. The 1.5 s allows for human reaction time: phase 2 measured a median of 1.1 s and a 90th percentile of 1.6 s.
- `sham` and `distractor`: same rule as `anomaly`, but for sham and door clips.
- `off`: every window from an `off` clip.
- `ignore`: anything else, meaning transitions around the cue. Ignored windows are kept in the files but never used for training or scoring.

**Files**
- `features/windows_train.npz` and `features/windows_test.npz`. Key `X` holds float32 `(N, 61, 40)`.
- `features/windows_train.csv` and `features/windows_test.csv` have one row per window, **in the same order as `X`**, with columns `file, split, session, placement, label, kind, severity, start_s, end_s, target`.
  - `start_s` and `end_s` are seconds from the start of the original clip, including the 0.5 s that was dropped.
- `features/feature_config.json` holds every number above, so the firmware and later notebooks read it from here instead of hard-coding it.

**Firmware notes (from phase 2)**
- DC removal has no effect on the features, because the mel filters start at 50 Hz. The ESP32 can skip it.
- The Hann window is the *periodic* form, which is librosa's default.
- The mel filterbank must be regenerated from `feature_config.json`.

**Data findings (from phase 2)**
- `inlet1` gives the biggest change, about -9 dB. `inlet2` is about -2.5 dB and `outlet1` about -3 dB.
- `outlet2` is nearly inaudible, at about +1 dB, about the same as `sham_outlet`.
- Door slams leave the sound 3–5 dB quieter afterwards, which comes from the microphone's automatic gain.
- `off` is only about 11 dB quieter than the running pump, not silent.
- Expect a low hit rate on `outlet2` and some false alarms on doors. Report these honestly; do not tune them away using the test split.

## Model contract (phase 3 produces it; phases 4 and 5 rely on it)

**Training data**
- Train only on train windows with `target == normal`.
- Keep 20 % of the train **normal clips** aside as validation, split by clip and not by window, using seed 42.
- Normalisation: per-mel-bin mean and std, computed from the training-normal windows only. Saved to `models/norm.npz` with keys `mean` and `std`, each of shape `(40,)`.

**Score**
- An anomaly score per window: the reconstruction MSE of an autoencoder. Higher means more abnormal.

**Threshold**
- Chosen **without the test split**: the 99th percentile of the validation-normal scores.
- Also report what the train-split anomaly, sham and distractor windows score at that threshold.
- Saved to `models/threshold.json` with keys `threshold`, `method` and `percentile`.

**Model files**
- `models/autoencoder.keras`: the float model.
- `models/autoencoder_int8.tflite`: full-integer quantised, calibrated on training-normal windows.
- `models/model_data.h`: a C array for the ESP32.

**Size limits**
- The int8 model must be **≤ 150 KB**, with a tensor arena estimate of ≤ 200 KB.
- One window must run in well under 0.5 s on the ESP32-S3, which means keeping it to a few million MACs at most.

**Baseline**
- Fit at least one simple baseline on the same data and record its score function in `results/03_*`. Example: Mahalanobis distance or IsolationForest on per-window mean and std of each mel bin.

## Evaluation contract (phase 4)

**Window level**
- ROC-AUC and PR-AUC for normal versus anomaly.
- Detection rate at the saved threshold for each `kind` and `severity`, and separately for inlet and outlet.
- False-positive rate on `normal`, `sham` and `distractor` windows.
- What happens on `off`.

**Alarm level (what the LED would show)**
- Rule: alarm when **2 of the last 3 windows** are above the threshold. Windows overlap by 0.5 s, so this covers about 2 s of audio.
- Report false alarms per hour on `normal` clips.
- Report the hit rate per anomaly trial: at least one alarm inside the cue.
- Report the detection delay: time from `cue_on_s` to the first alarm.

**Breakdowns**
- By `session` and `placement`, to check that B and C do not do worse.

**Comparisons**
- The float model, the int8 TFLite model, and the baseline.

**Outputs**
- `results/04_metrics.json` and figures saved as `results/04_*.png`.

## Running
From the repo root: `source ../tools/env.sh && uv sync`. Then open the notebooks in PyCharm with the `.venv` interpreter, or use `uv run jupyter lab`. Every notebook can be run top to bottom on its own, using relative paths from `notebooks/`.

## Iteration 1 results (sealed test, int8 autoencoder)

**What works**
- The int8 model is 9.7 KB, about 3k params and 0.19 M MACs, and agrees with the float model (r = 0.994 on test).
- `inlet1`, `inlet2` and `outlet1` are caught in 100 % of windows. Trials are caught 18/19, with a median delay of about 2 s.
- Placements B and C do no worse than A.

**What fails**
- About 82 false alarms per hour on normal running: 6 % of normal windows are flagged, against the 1 % target. S3 alone has 22 %.
- About half of `outlet2` windows are missed.
- 9 of 10 sham trials and both door trials raise an alarm, so the detector reacts to *any* change in sound.

**Baseline**
- The Mahalanobis baseline has a higher AUC (0.995) and catches all of `outlet2`, but it is even worse on shams.

## Rest of the internship (iteration 2 onward)

Each step is a new notebook, so iteration 1 stays reproducible. Keep the test split sealed: only the final notebook of an iteration may read it.

| # | Phase | What to do | Done when |
|---|---|---|---|
| 5 | Validation fix | Use more validation clips, and use whole-session holdout (leave-one-session-out across S1–S6) on the train split to set the threshold. Report how the false-positive rate varies by session. | The threshold is stable across folds, and the validation false-positive rate predicts test within about 2 points. |
| 6 | Alarm logic | Tune persistence (k of n windows, minimum duration) on the train split only, targeting at most 1 false alarm per hour. | A curve of false alarms per hour against trial hit rate, made on train. |
| 7 | Sham/door rejection | Compare: (a) a supervised classifier for normal / inlet / outlet / other (sham, door, off) on the same log-mel features; (b) the autoencoder score plus a second-stage classifier. Both must fit in 150 KB int8. | Shams and doors flagged in under 10 % of windows, with blockages still above 95 %. |
| 8 | Re-test | One new `05_evaluate_v2.ipynb` on the sealed test split, with the same metrics as notebook 04. | Iteration-2 numbers sit next to iteration 1's. |
| 9 | Optional new data | Re-record a stronger `outlet2`, plus a whole new session that goes only into test, so you can make an honest claim about a new day or placement. | |
| 10 | Firmware | Phase 9 sketch: on-device log-mel matching `feature_config.json` (check it against Python on the same WAV), TFLite Micro with `model_data.h`, the alarm rule, and LED colours. Measure latency and arena size. | The board's scores match Python on recorded clips, and the LED reacts live. |
| 11 | Report | Write-up from `results/`: method, iteration 1 vs 2, limitations (shuffle-split optimism, small groups). | |
