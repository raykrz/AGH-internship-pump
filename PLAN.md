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

## Iteration 2 contract (approved 2026-12-14)

This replaces the earlier "rest of the internship" roadmap, which is kept in git commit `V1`. Iteration 1 notebooks 01–04, `models/` and `results/0[1-4]_*` stay exactly as they are.

**Decisions from the owner**

| Topic | Decision | Consequence |
|---|---|---|
| New recordings | None. Only the 175 recorded clips are used. | No "≤ 1 false alarm per hour" claim is possible. There are only 47 min of train-normal audio and 20 min of test-normal audio, and such a claim would need about 3 h with zero alarms. Targets are goals; results are reported with their counts and upper bounds. |
| Labels `1` and `2` | Both are finger blockages. | They are called **finger condition 1 / 2**, not severity. They are reported separately, with no ranking. |
| Pump `off` | It is "nothing": it is not a fault and must never raise an alarm. | It is used to (a) teach a "nothing / pump not running" state that gates the detector, and (b) test microphone-level calibration. |
| Test split (53 clips) | It stays sealed until the owner explicitly authorises the final run. | It was scored once in iteration 1, so the iteration-2 final run is reported as **"test set seen once before"**. |

**Data rule.** Notebooks 05–08 read only `features/windows_train.{npz,csv}`, `dataset/metadata.csv` rows with `split == "train"`, and `dataset/train/` WAVs. Each one asserts this and fails otherwise. Notebook 09 is the only place the test split may be opened, and only after authorisation.

**Folds.** Outer folds are leave-one-session-out over S1–S6 within the 122 train clips, giving 6 folds. They are saved in `results/v2/05/folds.csv`. Anything that is fitted or chosen inside a fold uses only that fold's training sessions. Threshold calibration uses *inner* leave-one-session-out over the remaining 5 sessions. The outer held-out session is never used for fitting, calibration, early stopping or quantisation.

**Threshold rule (no double use).** For each fitted scorer, the threshold is `c × median(score of its own training-normal windows)`. The multiplier `c` is chosen on pooled inner out-of-fold normal-window scores, so that `target_fp` of them lie above the threshold. `target_fp` defaults to 1 %, and notebook 08 may change it. The final refit on all train data reuses the same `c` rule. Autoencoders train for a fixed number of epochs, so they need no early-stopping split.

**Event rule.** Shared code lives in `src/pumpdet/events.py` and is tested by `tests/test_events.py`.
- **Decisions:** one per window, at `end_s`, in time order within a clip. The alarm state starts OFF at each clip start, and windows from different clips are never joined. `ignore` windows are still scored and replayed, as on the board.
- **Default persistence:** the alarm is ON when at least 2 of the last 3 decisions are above the threshold. An *episode* starts on a rising edge.
- **Gate:** if the "nothing" detector says the pump is not running, that window's decision is forced below the threshold.
- **Zone of a trial:** `(cue_on_s + 0.5, cue_off_s + 0.5]`, measured on decision times.
- **Blockage trial outcomes:**
  - **hit:** an episode starts inside the zone;
  - **carry-in:** the alarm is already ON at the last decision at or before `cue_on_s + 0.5`, and no new episode starts inside the zone;
  - **miss:** everything else.

  Carry-ins are not hits. Every trial stays in the denominator.
- **Delay:** the first in-zone onset minus `cue_on_s`. It is **cue-relative**: it includes the human reaction time, measured in phase 2 at a median of 1.1 s.
- **Sham / door trials:** an episode starting inside the zone is a *nuisance alarm*. Carry-ins are reported separately.
- **False alarms:**
  - every episode in a `normal` clip;
  - every episode in an `off` clip;
  - episodes in trial clips that start outside `[cue_on_s, cue_off_s + 2.0]`.

  Exposure is the number of decisions × 0.5 s, counting only the part of each clip that can produce a false alarm.
- **Reporting:** each rate comes with its counts, pooled and per session. False alarms per hour get an exact Poisson 95 % upper bound. Trial proportions get Clopper–Pearson 95 % intervals.

**Experiments** (development estimates; selecting on outer folds makes them optimistic)

| ID | Scorer | Features | Notebook |
|---|---|---|---|
| E0 | Frame autoencoder (iteration-1 architecture), refitted per fold | v1 log-mel | 05 |
| E1 | Mahalanobis (Ledoit-Wolf) | v1 per-band mean and std (80) | 05 |
| E2 | E1 | frame-centred log-mel mean/std (80): shape only | 06 |
| E3 | E1 | centred + mean and std of the frame level (82) | 06 |
| E-cal | Best of E1–E3 | minus the session's `off` spectrum (S2, S4, S5, S6 only, because the S1 and S3 off clips are in test) | 06 |
| E-nothing | Pump-running detector | frame level, or a small classifier | 06 |
| E4 | L2 logistic regression: nothing / normal / blocked; shams and doors are "normal"; weighted per trial | v1 (80) | 07 |
| E5 | E4 | E3 features (82) | 07 |
| E6 | MLP 32-16 | best feature set | 07, only if E4/E5 clearly underfit |

Feature v2 (centring) is computed from the existing v1 arrays: `X - X.mean(axis=2, keepdims=True)`, with the level `X.mean(axis=2)`. The v1 contract and the WAV pipeline do not change.

**Selection criteria (fixed before running)**, applied in notebook 08 to pooled outer-fold results with the gate and the best persistence rule:
1. Hit rate ≥ 90 % on blockage trials excluding `outlet2` (outlet2 is reported separately).
2. Among the scorers that pass, the lowest false alarms per hour on normal and off clips.
3. If tied, the fewest sham and door nuisance alarms.
4. If still tied, the simplest model.

If no scorer meets criterion 1, the best trade-off is shown and the gap is reported. The goals, which are not claims, are: ≤ 1 false alarm per hour, ≥ 95 % hits excluding outlet2, ≤ 5 % sham and door nuisance alarms.

**Notebooks and outputs**

| Notebook | Output folder | Status |
|---|---|---|
| `05_grouped_validation.ipynb` | `results/v2/05/` | done |
| `06_features_calibration.ipynb` | `results/v2/06/` | done |
| `07_supervised_models.ipynb` | `results/v2/07/` | done |
| `08_alarm_rule_and_freeze.ipynb` | `results/v2/08/`, `models/v2/` | done: E1, 4 consecutive, target_fp 0.2 % |
| `09_final_evaluation_v2.ipynb` | `results/v2/09/` | done: run once on 2026-12-14, authorised by the owner |

**Not included:** new recordings, firmware and on-board measurements, temporal CNNs, harmonic features, mixture models and a causal-DC ablation. DC removal has no effect on the features: mel bands start at 50 Hz, as shown in phase 2.

## Iteration 2 results (final run, test set seen once before in iteration 1)

The frozen detector is E1 (Ledoit-Wolf Mahalanobis on per-band mean/std), gated by the pump-running detector, alarming after 4 consecutive windows above the threshold (`target_fp` 0.2 %). It was scored once on the 53 test clips; nothing was tuned on them. The output is in `results/v2/09/`.

| Measure | Result | Goal |
|---|---|---|
| Blockage trials excluding outlet2 | **14/14 hits**, 0 carry-ins (95 % CI 77–100 %) | ≥ 95 %: met on the count, not provable at n = 14 |
| outlet2 | 0/5 | reported separately |
| False alarms on normal + off clips | **0 in 20 min** (95 % upper bound 9.0/h) | ≤ 1/h: not provable with 20 min |
| False alarms in trial clips, outside the cue | 0 in 5.6 min | |
| Sham nuisance alarms | 0/10 | |
| Door nuisance alarms | 1/2 | |
| Sham + door combined | 1/12 = 8.3 % (95 % CI 0.2–38 %) | ≤ 5 %: **missed** |
| Cue-relative delay (median, P90) | 3.5 s, 4.1 s (includes about 1.1 s human reaction) | |

Iteration 1's "18/19 trials, 82 FA/h, 9/10 shams, 2/2 doors" used a more generous hit definition and no gate, so it is not the same measure.
