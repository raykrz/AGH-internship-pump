"""Event (alarm) rule of the iteration-2 contract, PLAN.md section "Event rule".

Pure numpy / pandas / scipy. Tested by tests/test_events.py.

Pipeline:
    replay(df)          one decision per window -> alarm state and episode onsets, per clip
    clip_outcomes(rep)  one row per clip: trial outcome, delay, false-alarm episodes and exposure
    summarise(clips)    pooled ("all") and per-session counts, rates and 95 % intervals
    evaluate_events(df) all three in one call -> (clips, summary)

Conventions (contract defaults):
- A decision is made at the window's `end_s`. It is "above" when `score > threshold` (strictly).
- The alarm starts OFF at every clip and clips are never joined.
- Alarm ON when >= k of the last n decisions are above (k=2, n=3). At a clip start only the
  decisions seen so far count, so the first k-1 decisions can never be ON.
- An episode starts on a rising edge (OFF -> ON) of the alarm state.
- Trial zone on decision times: (cue_on_s + 0.5, cue_off_s + 0.5].
- False-alarm region of a trial clip: decisions outside [cue_on_s, cue_off_s + 2.0].
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2

HOP_S = 0.5
ZONE_OFFSETS = (0.5, 0.5)       # zone = (cue_on + a, cue_off + b]
FA_EXCLUSION = (0.0, 2.0)       # trial false alarms only outside [cue_on + a, cue_off + b]
BLOCKAGE_KINDS = ("anomaly_inlet", "anomaly_outlet")
NUISANCE_KINDS = ("sham", "distractor")
NO_TRIAL_KINDS = ("normal", "off")
CLIP_COLS = ["session", "label", "kind", "cue_on_s", "cue_off_s"]


# ----------------------------------------------------------------------------- one clip
def k_of_n(flags, k: int = 2, n: int = 3) -> np.ndarray:
    """ON at decision i when at least k of decisions i-n+1..i are above (only those seen so far at the start)."""
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    f = np.asarray(flags, dtype=bool).astype(int)
    if f.size == 0:
        return np.zeros(0, bool)
    return np.convolve(f, np.ones(n, int))[: f.size] >= k


def alarm_state(flags, k: int = 2, n: int = 3, release_flags=None, release_m: int | None = None) -> np.ndarray:
    """Causal alarm state for one clip, starting OFF.

    Default (both release arguments None): ON exactly when k_of_n(flags) holds (the contract rule).
    Optional release rules, only one at a time:
    - hysteresis: `release_flags` = decisions above a LOWER release threshold. Arming still needs
      k_of_n(flags); once ON the alarm stays ON while k_of_n(release_flags) (or k_of_n(flags)) holds.
    - `release_m`: once ON the alarm stays ON until m consecutive decisions are below the threshold.
      The release wins at the decision where the m-th low arrives; it can re-arm from the next one.
    """
    arm = k_of_n(flags, k, n)
    if release_flags is None and release_m is None:
        return arm
    if release_flags is not None and release_m is not None:
        raise ValueError("choose one release rule: release_flags (hysteresis) or release_m")
    f = np.asarray(flags, dtype=bool)
    if release_flags is not None:
        hold = k_of_n(release_flags, k, n)
        if hold.shape != arm.shape:
            raise ValueError("release_flags must have the same length as flags")
    elif release_m < 1:
        raise ValueError("release_m must be >= 1")
    out = np.zeros(arm.size, bool)
    on, lows = False, 0
    for i in range(arm.size):
        if not on:
            on, lows = bool(arm[i]), 0
        elif release_flags is not None:
            on = bool(hold[i] or arm[i])
        else:
            lows = 0 if f[i] else lows + 1
            on = lows < release_m
        out[i] = on
    return out


def rising_edges(state) -> np.ndarray:
    """Episode onsets: True where the state goes OFF -> ON (the state before a clip is OFF)."""
    s = np.asarray(state, dtype=bool)
    return s & ~np.r_[False, s[:-1]]


# ----------------------------------------------------------------------------- intervals
def poisson_upper(k: int, exposure_h: float, conf: float = 0.95) -> float:
    """Exact one-sided Poisson upper bound on events per hour (0 events in 3 h -> about 1.0 / h)."""
    if not exposure_h > 0:
        return np.nan
    return float(chi2.ppf(conf, 2 * (k + 1)) / 2 / exposure_h)


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson interval for k successes in n trials; (nan, nan) when n == 0."""
    if n == 0:
        return np.nan, np.nan
    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


# ----------------------------------------------------------------------------- dataframe level
def _check_windows(df: pd.DataFrame, cols) -> None:
    missing = [c for c in ["file", "end_s", *CLIP_COLS, *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df.duplicated(["file", "end_s"]).any():
        raise ValueError("duplicate (file, end_s) windows: a file id appears more than once "
                         "(e.g. two scorers or folds concatenated); evaluate them separately")
    per_file = df[["file", *CLIP_COLS]].drop_duplicates()
    if per_file["file"].duplicated().any():
        raise ValueError("a file id maps to more than one session/label/kind/cue time")
    bad_kind = set(df["kind"]) - set(BLOCKAGE_KINDS + NUISANCE_KINDS + NO_TRIAL_KINDS)
    if bad_kind:
        raise ValueError(f"unknown kind(s): {sorted(bad_kind)}")
    trial = df["kind"].isin(BLOCKAGE_KINDS + NUISANCE_KINDS)
    if df.loc[trial, ["cue_on_s", "cue_off_s"]].isna().any().any():
        raise ValueError("trial windows need cue_on_s and cue_off_s")


def replay(df: pd.DataFrame, k: int = 2, n: int = 3, flag_col: str | None = None,
           score_col: str = "score", threshold_col: str = "threshold",
           release_threshold_col: str | None = None, release_m: int | None = None,
           gate_col: str | None = None) -> pd.DataFrame:
    """Replay every clip window by window, as the board would (ignore windows included).

    The decision is `df[flag_col]` if given, else `score > threshold`. With `gate_col` (True = the
    "nothing" detector says the pump is not running), that window's decision is forced below.
    Returns a copy sorted by (file, end_s) with added bool columns `decision`, `alarm`, `onset`.
    """
    need = [flag_col] if flag_col else [score_col, threshold_col]
    need += [c for c in (release_threshold_col, gate_col) if c]
    _check_windows(df, need)
    d = df.sort_values(["file", "end_s"], kind="stable").copy()
    if flag_col:
        dec = d[flag_col].astype(bool).to_numpy()
    else:
        if d[[score_col, threshold_col]].isna().any().any():
            raise ValueError("NaN score or threshold")
        dec = (d[score_col] > d[threshold_col]).to_numpy()
    rel = (d[score_col] > d[release_threshold_col]).to_numpy() if release_threshold_col else None
    if gate_col:
        g = d[gate_col].astype(bool).to_numpy()
        dec = dec & ~g
        rel = None if rel is None else rel & ~g
    d["decision"] = dec
    alarm, onset = np.zeros(len(d), bool), np.zeros(len(d), bool)
    for idx in d.groupby("file", sort=False).indices.values():   # row positions of one clip, in time order
        alarm[idx] = alarm_state(dec[idx], k, n, None if rel is None else rel[idx], release_m)
        onset[idx] = rising_edges(alarm[idx])
    d["alarm"], d["onset"] = alarm, onset
    return d


def clip_outcomes(rep: pd.DataFrame, zone_offsets=ZONE_OFFSETS, fa_exclusion=FA_EXCLUSION,
                  hop_s: float = HOP_S) -> pd.DataFrame:
    """One row per clip from `replay` output.

    Trials (blockage, sham, door): zone = (cue_on + zone_offsets[0], cue_off + zone_offsets[1]].
      blockage outcome: hit (an onset in the zone) / carry_in (alarm ON at the last decision at or
      before the zone start and no onset in the zone) / miss. Sham and door use the same test and
      call them nuisance / carry_in / quiet. delay_s = first in-zone onset - cue_on_s.
    False alarms: every onset of a normal or off clip; onsets of a trial clip outside
      [cue_on + fa_exclusion[0], cue_off + fa_exclusion[1]]. Exposure = counted decisions x hop_s.
    """
    rows = []
    for file, g in rep.groupby("file", sort=False):
        t, a, o = g["end_s"].to_numpy(), g["alarm"].to_numpy(bool), g["onset"].to_numpy(bool)
        r = {"file": file, **g.iloc[0][CLIP_COLS].to_dict(), "n_decisions": len(g), "n_episodes": int(o.sum())}
        kind, label = r["kind"], r["label"]
        r["finger"] = float(label[-1]) if kind in BLOCKAGE_KINDS else np.nan
        r["trial"] = "blockage" if kind in BLOCKAGE_KINDS else "nuisance" if kind in NUISANCE_KINDS else ""
        if r["trial"]:
            on, off = r["cue_on_s"], r["cue_off_s"]
            z0, z1 = on + zone_offsets[0], off + zone_offsets[1]
            in_zone = (t > z0) & (t <= z1)
            before = t <= z0
            onset_in_zone = bool((o & in_zone).any())
            carry = bool(a[before][-1]) if before.any() else False
            if onset_in_zone:
                out = "hit" if r["trial"] == "blockage" else "nuisance"
            elif carry:
                out = "carry_in"
            else:
                out = "miss" if r["trial"] == "blockage" else "quiet"
            fa_region = ~((t >= on + fa_exclusion[0]) & (t <= off + fa_exclusion[1]))
            r.update(outcome=out, on_at_zone_start=carry,
                     delay_s=float(t[o & in_zone][0] - on) if onset_in_zone else np.nan,
                     fa_episodes=int((o & fa_region).sum()), fa_exposure_s=float(fa_region.sum() * hop_s))
        else:
            r.update(outcome="", on_at_zone_start=False, delay_s=np.nan,
                     fa_episodes=int(o.sum()), fa_exposure_s=float(len(g) * hop_s))
        rows.append(r)
    return pd.DataFrame(rows)


def _groups(c: pd.DataFrame):
    blk, nui = c["trial"] == "blockage", c["trial"] == "nuisance"
    lab = c["label"]
    blockage = {"all blockage": blk, "blockage excl outlet2": blk & (lab != "outlet2"),
                **{l: blk & (lab == l) for l in ["inlet1", "inlet2", "outlet1", "outlet2"]},
                "finger 1": blk & (c["finger"] == 1), "finger 2": blk & (c["finger"] == 2),
                "inlet port": c["kind"] == "anomaly_inlet", "outlet port": c["kind"] == "anomaly_outlet"}
    nuisance = {l: nui & (lab == l) for l in ["sham_inlet", "sham_outlet", "door"]}
    nuisance.update({"sham (both)": c["kind"] == "sham", "sham + door": nui})
    fa = {"normal clips": c["kind"] == "normal", "off clips": c["kind"] == "off",
          "normal + off clips": c["kind"].isin(NO_TRIAL_KINDS), "trial clips (outside cue)": blk | nui,
          "all clips": pd.Series(True, index=c.index)}
    return blockage, nuisance, fa


def summarise(clips: pd.DataFrame, conf: float = 0.95) -> pd.DataFrame:
    """Long table, pooled (session == "all") and per session, every row with its denominator.

    metric:
      hit / carry_in / miss            blockage trials, value = count / trials, Clopper-Pearson CI
      nuisance / carry_in / quiet      sham and door trials, same
      fa_per_h                         false-alarm episodes per hour, ci_hi = exact Poisson upper bound
      delay_s                          over hits: value = median, ci_lo = min, ci_hi = max
    An empty denominator gives value NaN (never 0).
    """
    rows = []
    scopes = [("all", clips)] + [(s, g) for s, g in clips.groupby("session", sort=True)]
    for scope, c in scopes:
        blockage, nuisance, fa = _groups(c)
        for section, groups, outcomes in [("blockage", blockage, ["hit", "carry_in", "miss"]),
                                          ("nuisance", nuisance, ["nuisance", "carry_in", "quiet"])]:
            for name, m in groups.items():
                sub = c[m]
                for oc in outcomes:
                    k, n = int((sub["outcome"] == oc).sum()), len(sub)
                    lo, hi = clopper_pearson(k, n, conf)
                    rows.append(dict(session=scope, section=section, group=name, metric=oc, count=k, denom=n,
                                     denom_unit="trials", value=k / n if n else np.nan, ci_lo=lo, ci_hi=hi))
                if section == "blockage":
                    d = sub.loc[sub["outcome"] == "hit", "delay_s"]
                    rows.append(dict(session=scope, section="delay", group=name, metric="delay_s", count=len(d),
                                     denom=len(d), denom_unit="hits", value=d.median() if len(d) else np.nan,
                                     ci_lo=d.min() if len(d) else np.nan, ci_hi=d.max() if len(d) else np.nan))
        for name, m in fa.items():
            sub = c[m]
            k, h = int(sub["fa_episodes"].sum()), float(sub["fa_exposure_s"].sum()) / 3600
            rows.append(dict(session=scope, section="false_alarm", group=name, metric="fa_per_h", count=k,
                             denom=h, denom_unit="hours", value=k / h if h > 0 else np.nan, ci_lo=np.nan,
                             ci_hi=poisson_upper(k, h, conf)))
    return pd.DataFrame(rows)


def evaluate_events(df: pd.DataFrame, k: int = 2, n: int = 3, flag_col: str | None = None,
                    score_col: str = "score", threshold_col: str = "threshold",
                    release_threshold_col: str | None = None, release_m: int | None = None,
                    gate_col: str | None = None, zone_offsets=ZONE_OFFSETS, fa_exclusion=FA_EXCLUSION,
                    hop_s: float = HOP_S, conf: float = 0.95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-window dataframe -> (per-clip outcomes, pooled + per-session summary). Defaults = contract.

    Needed columns: file, session, label, kind, end_s, cue_on_s, cue_off_s and either
    score + threshold or `flag_col`. One scorer / one fold assignment per call.
    """
    rep = replay(df, k, n, flag_col, score_col, threshold_col, release_threshold_col, release_m, gate_col)
    clips = clip_outcomes(rep, zone_offsets, fa_exclusion, hop_s)
    return clips, summarise(clips, conf)
