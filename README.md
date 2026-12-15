# Pump blockage detection by sound (TinyML on ESP32-S3)

A small microcontroller listens to a USB air pump through a microphone and decides, every half second, whether the pump is **off**, **running normally** or **blocked**. All processing runs on the board. This is an internship research project on on-device anomaly detection.

**Result on the held-out test set:** 14 of 14 audible blockages detected, with no false alarms in 20 minutes of normal and pump-off sound. One type of outlet blockage was never detected (0 of 5), and one of two door slams caused a false alarm. See [Results](#results) and [Limitations](#limitations).

## How it works

```
microphone → 1 s window, every 0.5 s → log-mel spectrogram → 80 numbers → distance from normal → 4 in a row → alarm
   16 kHz                               61 frames × 40 bands   mean + std     Mahalanobis
                                                                per band
                                                  └→ "is the pump running?" gate (no alarm when off)
```

1. **Features.** Each second of sound becomes a log-mel spectrogram, summarised by the mean and standard deviation of each of its 40 frequency bands.
2. **Score.** The detector measures how far those 80 numbers are from normal pump sound, using a Mahalanobis distance with a Ledoit-Wolf covariance. It is fitted on normal sound only.
3. **Gate.** A two-input logistic regression recognises when the pump is off and blocks the alarm.
4. **Alarm.** The alarm turns on after 4 consecutive windows above the threshold.

The frozen detector is about 6,500 numbers (25.5 KB as float32): [`models/v2/detector.json`](models/v2/detector.json), or as a C header, [`models/v2/detector_params.h`](models/v2/detector_params.h).

![Mean spectrum per label, training clips](results/02_mean_spectrum.png)

*Average spectrum per label. `inlet1` changes the sound the most. `outlet2` is almost identical to `sham_outlet`, where a hand is near the outlet but blocks nothing.*

## Dataset

175 clips (103 minutes, 16 kHz mono 16-bit WAV) of one pump, recorded in six sessions on one day with three microphone placements.

| Label | Clips | Content |
|---|---:|---|
| `normal` | 68 | 60 s of normal running |
| `inlet1`, `inlet2` | 16, 15 | 20 s, with the inlet blocked by a finger for about 6 s |
| `outlet1`, `outlet2` | 16, 16 | 20 s, with the outlet blocked by a finger for about 6 s |
| `sham_inlet`, `sham_outlet` | 16, 16 | 20 s, with a hand near the port and nothing blocked |
| `door` | 6 | 20 s, with a door slam |
| `off` | 6 | 10 s with the pump switched off |

`1` and `2` are two finger conditions, not severity levels. In the 20 s clips, the board lit its LED at a random moment to cue the action and logged the time.

All sessions were shuffled together and split 70/30 by clip, stratified by label: 122 clips for training and 53 for testing. Cue times and labels are in [`dataset/metadata.csv`](dataset/metadata.csv).

## Results

### Iteration 2: final detector

Scored once on the 53 test clips, with everything frozen beforehand.

| Measure | Result | 95 % interval |
|---|---|---|
| Blockages detected, excluding `outlet2` | **14 / 14** | 77–100 % |
| `outlet2` detected | **0 / 5** | 0–52 % |
| False alarms, normal and pump off | **0 in 20 min** | up to 9 per hour |
| False alarms, hand near the pump | 0 / 10 | 0–31 % |
| False alarms, door slam | 1 / 2 | 1–99 % |
| Median delay after the cue | 3.5 s | includes about 1.1 s of human reaction |

### What changed from iteration 1

Iteration 1 used a small autoencoder and raised about 82 false alarms per hour. Its threshold came from only 10 validation clips, which were also used for early stopping.

Iteration 2 fixed this in three ways:
- **Validation:** whole sessions are held out in turn, so the threshold is set on sessions the model has not seen.
- **Pump-off gate:** silence no longer counts as a fault.
- **Alarm rule:** 4 windows in a row, chosen from 84 configurations using criteria written down in advance.

The simple statistical model tied with the autoencoder and a logistic regression on the main criteria, and won as the simplest. The two iterations count detections differently, so their hit rates are not directly comparable.

![Detection rate against false alarms for 84 configurations](results/v2/08/08_frontier.png)

*Cross-validated training results for all 84 configurations; the selected one is circled. These are optimistic, because the selection used the same folds.*

## On the board

| Item | Value |
|---|---|
| Board | ESP32-S3 (N8R8) |
| Microphone | MAX9814, analog, 40 dB gain |
| Output | Addressable LED strip |
| Processing time, measured | 39 ms per window, with a new window every 500 ms |

Strip colours: blue = pump off, green = normal, orange = sounds wrong, red = blocked.

Compiled on a computer, the board's C++ code gives the same decisions as the Python pipeline on five training clips ([`host_test/compare.py`](firmware/pump-detector/host_test/compare.py), run after notebook 02; it needs `clang++`).

**Open issue:** when the LED strip is lit from the board's 5 V pin, normal running is flagged as blocked. With the strip disconnected, the detector works. Electrical noise reaching the microphone is the likely cause. A lower strip brightness is being tried.

### Wiring

| Part | Board pin |
|---|---|
| Microphone `OUT` | GPIO 4 |
| Microphone `VDD` and `GAIN` | 3.3 V |
| LED strip `DIN` | GPIO 21, through a 200 Ω resistor |
| LED strip `5V` | 5V |
| microSD module (recording only) | SCK 12, MISO 13, MOSI 11, CS 10 |

All grounds are connected to the board's `GND`. The programs assume 10 LEDs; change `NUM_LEDS` if your strip differs.

### Running it

You need [PlatformIO](https://platformio.org/install/cli). Connect the board by USB, then:

```bash
cd firmware/pump-detector
pio run -e live -t upload -t monitor
```

The monitor prints one line per window with the score, the pump state and the processing time. Type `b 20` (0 to 255) to change the strip brightness.

| Program | Purpose |
|---|---|
| `live` | Live detector with the LED strip |
| `sdrec` | Dataset recorder: clips and cued trials to the SD card |
| `phase9` | LED strip test |
| `phase2`, `phase5` | Microphone and SD card tests |

The detector was fitted to one pump and one microphone setup. A different setup will probably need new recordings and a new model.

## Repository

| Path | Content |
|---|---|
| [`PLAN.md`](PLAN.md) | Method, rules and results in full detail |
| [`dataset/`](dataset) | Audio clips, already split, and their metadata |
| [`notebooks/`](notebooks) | The whole pipeline, numbered in order |
| [`src/pumpdet/`](src/pumpdet) | Shared code: features, gate, calibration, alarm scoring |
| [`firmware/pump-detector/`](firmware/pump-detector) | Board programs (PlatformIO, C++) |
| [`tests/`](tests) | Checks for the shared code |
| [`models/`](models) | Iteration 1 models; the final detector is in `models/v2/` |
| [`results/`](results) | Figures and metrics; iteration 2 is in `results/v2/` |
| [`iteration-2-review/`](iteration-2-review) | AI-generated review (ChatGPT) that informed iteration 2 |

| Notebook | Purpose |
|---|---|
| `01_build_dataset` | Shuffle and split the recordings |
| `02_clean_and_features` | Check the audio and compute the features |
| `03_train`, `04_evaluate` | Iteration 1: autoencoder and its test |
| `05_grouped_validation` | Session-by-session validation and a stricter alarm count |
| `06_features_calibration` | Feature variants, pump-off gate, calibration |
| `07_supervised_models` | Classifiers trained on blockages and false triggers |
| `08_alarm_rule_and_freeze` | Choose the detector and freeze it |
| `09_final_evaluation_v2` | Final test |

## Getting started

You need [uv](https://docs.astral.sh/uv/); it installs the right Python version (3.12) if you don't have it.

```bash
git clone https://github.com/raykrz/AGH-internship-pump.git
cd AGH-internship-pump
uv sync
uv run jupyter lab
```

The notebooks are saved with their outputs, so you can read them without running anything. To run them:

- **Start with notebook 02.** It rebuilds `features/`, which is not stored in the repository.
- **Skip notebook 01.** It needs the original session recordings, which are not included. Its output is already in `dataset/`.
- **Don't re-run 08 or 09.** 08 would overwrite the frozen detector. 09 is a one-time test and refuses to overwrite its results.

Run the checks:

```bash
for t in tests/test_*.py; do uv run python "$t"; done
```

## Limitations

- **Small test set.** With 20 minutes of normal sound, the false-alarm rate is only known to be below about 9 per hour. Showing less than 1 per hour would take about 3 hours without a false alarm.
- **One pump, one day.** Nothing here shows how the detector behaves with another pump, room or day.
- **Shuffled split.** Training and test clips come from the same sessions, which makes the results optimistic.
- **Reused test set.** The 53 test clips had already been scored once in iteration 1.
- **`outlet2` is not detected.** It barely changes the sound at the microphone.
- **Door slams** can still trigger an alarm.
