# Can sound distinguish a blockage from a nearby hand?

The ESP32-S3 should identify inlet and outlet restrictions using microphone audio alone. The research comparison should include detection quality, nuisance rejection, latency, memory, energy and robustness. A statistical method is a credible deployment candidate.

## Iteration 1 evidence supplied by the project owner

One pump, one day, six sessions, three placements, 175 clips. A random stratified clip split put 122 clips in development and 53 in test. The test included 19 blockage trials, 10 shams, two door trials and 20 minutes of nominal normal recordings. Results below are reported figures, without a new test run.

| Measure | Frame AE | Mahalanobis |
|---|---:|---:|
| Normal vs blockage ROC-AUC | 0.968 | 0.995 |
| Window recall | 87.2% | 97.9% |
| Window precision | 40.7% | 46.5% |
| Normal windows flagged | 6.0% | 5.3% |
| Alarm episodes per normal hour | 82 | 91 |
| Blockage trials with alarm overlap | 18/19 | 19/19 |
| Sham and door trials with alarm overlap | 9/10 and 2/2 | 9/10 and 2/2 |
| outlet2 and sham_outlet windows flagged | 51% and 57% | 92% and 65% |

Both methods respond frequently to interventions without a fault. Mahalanobis ranks faults above ordinary normal sound particularly well, yet produces more alarm episodes at its chosen operating point. Neither result proves specificity. Normal-only accuracy would be 2,990/3,131 or 95.5% on the normal-vs-blockage window subset. Accuracy alone is misleading. The AE's normal false-positive rate reportedly varies from 0% in S1 and S4 to 22% in S3. Investigate noise, gain, mounting and operating drift without asserting a cause.

## Five priorities to challenge

| Rank | Proposed change | Anticipated trade-off | Development check |
|---|---|---|---|
| 1 | Whole-session validation and event calibration | May reduce false alarms at the expense of weak-fault recall | Compare pooled and worst-session timely recall vs alarms/hour |
| 2 | Train with shams and doors as negatives | May reject interventions but overfit the operator | Evaluate held-out sham and fault trials per port |
| 3 | Separate spectral shape from level | May suppress AGC effects and discard real level changes | Matched feature ablation and door recovery plots |
| 4 | Verify restrictions and collect independent runs | Improves evidence quality, may reveal lower true recall | Predefine severity, verify timing and log exposure |
| 5 | Tune persistence and hysteresis | May reject short spikes and delay genuine alarms | Replay identical chronological scores with alternative rules |

Do the inexpensive development comparisons before the recording day. Decide the event definition before model selection.

## Corrections to investigate

- Notebook 04 computes alarm state over all windows at window end. It credits any active alarm from cue onset through 1.5 s after cue end. The recorded flag at the first in-zone decision is ambiguous. Use a rising edge, retain pre-existing alarms as separate failures and count misses in the denominator. Without independent timestamps label latency cue-relative. Do not subtract aggregate medians to infer physical delay.
- Notebook 03 uses anomaly AUC versus ten validation-normal clips for architecture selection. Describe this as normal-only fitting with label-informed selection. Compare refitted models on identical groups. Ledoit-Wolf shrinkage is already present.
- Notebook 02 subtracts a whole-clip mean and permits post-cue normals after 1.5 s. Compare causal window DC removal and pure normals vs pre-cue additions. Evaluate door recovery separately. Never let a model exploit cue timing or future samples.
- The development data contains roughly 44 physical fault trials, not hundreds of independent faults. Weight by trial and examine per-session results. Placements B and C each coincide with a single session. A held-out session does not isolate a causal placement effect.
- PLAN.md calls 1 mild and 2 strong. The owner's reported sound levels are roughly −9, −2.5, −3 and +1 dB for inlet1, inlet2, outlet1 and outlet2. Clarify protocol before interpreting the numbers. Acoustic level alone does not establish physical severity. Distinguish 100% trial coverage from 92% window detection for the baseline on outlet2.

## Controlled comparison

| ID | Model | Features |
|---|---|---|
| E0 | Existing frame AE, refitted | Original |
| E1 | Ledoit-Wolf Mahalanobis | Original |
| E2 | Same statistical method | Frame-centred log-mel |
| E3 | Same statistical method | Centred plus level |
| E4 | L2 logistic regression | Original means and standard deviations |
| E5 | Same classifier | Centred plus level |
| E6 | Small MLP | Centred plus level |
| E7 | Selected simple classifier | Optional harmonic and band-ratio additions |
| E8 | Temporal CNN | Optional chronological log-mel |

Use common outer folds, a single stated alarm convention and matched operating constraints. Isolate a change of DC procedure from a change of model. Keep a normal-only comparison for the internship. Gate E7 on repeatable spectral evidence and E8 on time-dependent errors. Defer mixtures until repeated distinct normal regimes are demonstrated. A cascade can never recover a fault the first stage rejects.

## Candidate targets requiring owner agreement

At most one false alarm episode per normal hour, ≥95% verified strong-fault event recall, ≥90% of all events detected within three seconds of physical onset, ≤5% alarmed shams and ≤5% alarmed door trials. Report weak faults separately. These event targets differ from the current window targets. Show exact counts, uncertainty and feasibility. Use cue-relative metrics where necessary. For the ESP32-S3 retain the 150 KB model and 200 KB arena ceilings and processing well below 500 ms per hop. A 50 ms objective is optional.

Hardware reference — [MAX9814 datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX9814.pdf). Gain selection, attack/release timing and AGC disable are distinct controls. Keep the main hardware configuration fixed. Treat AGC recovery as a hypothesis. A matched fixed-gain comparison needs a separately documented configuration.
