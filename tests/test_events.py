"""Assert-based tests for src/pumpdet. Run: uv run python tests/test_events.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pumpdet import calib, events as ev  # noqa: E402

HOP = 0.5


def clip(file, flags, kind="normal", label=None, session="S1", cue_on=np.nan, cue_off=np.nan):
    """Windows of one clip: 1 s long, 0.5 s hop, first window [0.5, 1.5] (like the real data)."""
    f = np.asarray(flags, float)
    start = 0.5 + HOP * np.arange(len(f))
    return pd.DataFrame({"file": file, "session": session, "label": label or kind, "kind": kind,
                         "start_s": start, "end_s": start + 1.0, "cue_on_s": cue_on, "cue_off_s": cue_off,
                         "score": f, "threshold": 0.5})


def trial(file, on_times, kind="anomaly_inlet", label="inlet1", session="S1", cue_on=6.0, cue_off=12.0, n=38):
    """A 20 s trial whose decisions are above at the given decision times (end_s)."""
    end = 1.5 + HOP * np.arange(n)
    return clip(file, np.isin(end, on_times), kind, label, session, cue_on, cue_off)


def outcome(df, **kw):
    c, _ = ev.evaluate_events(df, **kw)
    return c.set_index("file")


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def test_k_of_n_and_startup():
    assert ev.k_of_n([1, 1, 0, 0, 0], 2, 3).tolist() == [False, True, True, False, False]
    assert ev.k_of_n([1, 0, 1, 0, 0], 2, 3).tolist() == [False, False, True, False, False]
    # startup: with 3-of-3 nothing can alarm before the 3rd decision, even if all are above
    assert ev.k_of_n([1, 1, 1, 1], 3, 3).tolist() == [False, False, True, True]
    # k=1 <= available from the very first decision
    assert ev.k_of_n([1, 0, 0, 0], 1, 3).tolist() == [True, True, True, False]
    assert ev.k_of_n([], 2, 3).size == 0
    assert raises(lambda: ev.k_of_n([1], 4, 3))


def test_rising_edges_and_release_rules():
    assert ev.rising_edges([0, 1, 1, 0, 1]).tolist() == [False, True, False, False, True]
    assert ev.rising_edges([1, 1]).tolist() == [True, False]      # ON at the first decision = onset
    f = np.array([1, 1, 0, 0, 0, 0, 0], bool)
    assert ev.alarm_state(f).tolist() == [False, True, True, False, False, False, False]
    # m consecutive lows: stays ON until the 3rd low
    assert ev.alarm_state(f, release_m=3).tolist() == [False, True, True, True, False, False, False]
    # hysteresis: lower release threshold still exceeded at decisions 2..4 -> held ON through decision 5
    rel = np.array([1, 1, 1, 1, 1, 0, 0], bool)
    assert ev.alarm_state(f, release_flags=rel).tolist() == [False, True, True, True, True, True, False]
    # hysteresis never arms on release flags alone
    assert not ev.alarm_state(np.zeros(5, bool), release_flags=np.ones(5, bool)).any()
    assert raises(lambda: ev.alarm_state(f, release_flags=rel, release_m=2))


def test_overlapping_windows_one_episode():
    # 1 s windows, 0.5 s hop: a 3 s loud stretch covers ~5 overlapping windows -> one episode, not five
    d = clip("n1", [0] * 10 + [1] * 5 + [0] * 10)
    c = outcome(d)
    assert c.loc["n1", "n_episodes"] == 1 and c.loc["n1", "fa_episodes"] == 1
    assert c.loc["n1", "fa_exposure_s"] == 25 * 0.5


def test_hit_delay_and_zone_edges():
    # zone = (6.5, 12.5]; onset at 8.0 (above at 7.5 and 8.0) -> hit, delay = 8.0 - 6.0
    c = outcome(trial("t", [7.5, 8.0]))
    assert c.loc["t", "outcome"] == "hit" and c.loc["t", "delay_s"] == 2.0
    # onset exactly at cue_on + 0.5 = 6.5 is NOT in the zone (open lower edge) and is carried in
    c = outcome(trial("t", [6.0, 6.5, 7.0]))
    assert c.loc["t", "outcome"] == "carry_in" and np.isnan(c.loc["t", "delay_s"])
    # onset exactly at cue_off + 0.5 = 12.5 IS in the zone (closed upper edge)
    c = outcome(trial("t", [12.0, 12.5]))
    assert c.loc["t", "outcome"] == "hit" and c.loc["t", "delay_s"] == 6.5
    # nothing at all -> miss
    assert outcome(trial("t", []))["outcome"].iloc[0] == "miss"


def test_carry_in_is_not_a_hit():
    # ON from 4.0 and stays ON through the whole zone: no rising edge inside the zone
    c = outcome(trial("t", np.arange(3.5, 14.0, 0.5)))
    assert c.loc["t", "outcome"] == "carry_in" and c.loc["t", "on_at_zone_start"]
    # the carried-in episode started at 4.0 < cue_on, so it is also a false alarm
    assert c.loc["t", "fa_episodes"] == 1
    # an earlier episode that is OFF again by the zone start is not a carry-in: miss
    c = outcome(trial("t", [3.0, 3.5]))
    assert c.loc["t", "outcome"] == "miss" and not c.loc["t", "on_at_zone_start"]


def test_off_and_rearm_inside_zone_is_hit():
    # ON before the zone (6.0, 6.5), OFF at 7.5, re-armed at 9.0 -> hit at 9.0
    c = outcome(trial("t", [6.0, 6.5, 8.5, 9.0, 9.5]))
    assert c.loc["t", "on_at_zone_start"] and c.loc["t", "outcome"] == "hit"
    assert c.loc["t", "delay_s"] == 3.0


def test_release_transient_after_zone_not_hit():
    # cue_off = 12.0: onset at 13.0 > cue_off + 0.5 -> miss, and inside [cue_on, cue_off+2] so no FA either
    c = outcome(trial("t", [12.5, 13.0]))
    assert c.loc["t", "outcome"] == "miss" and c.loc["t", "fa_episodes"] == 0
    # onset at 14.5 > cue_off + 2.0 -> false alarm
    c = outcome(trial("t", [14.0, 14.5]))
    assert c.loc["t", "outcome"] == "miss" and c.loc["t", "fa_episodes"] == 1


def test_fa_exposure_trial():
    c = outcome(trial("t", []))
    t = 1.5 + 0.5 * np.arange(38)
    expected = (~((t >= 6.0) & (t <= 14.0))).sum() * 0.5
    assert c.loc["t", "fa_exposure_s"] == expected == (38 - 17) * 0.5


def test_sham_door_nuisance():
    d = pd.concat([trial("s", [8.0, 8.5], "sham", "sham_inlet"), trial("dr", np.arange(3.5, 14, 0.5), "distractor", "door"),
                   trial("q", [], "sham", "sham_outlet")])
    c = outcome(d)
    assert c.loc["s", "outcome"] == "nuisance" and c.loc["dr", "outcome"] == "carry_in" and c.loc["q", "outcome"] == "quiet"


def test_episode_never_crosses_clips():
    # clip a ends ON; clip b starts with one above decision: no carry-over, so b cannot alarm at its first
    d = pd.concat([clip("a", [0, 0, 1, 1]), clip("b", [1, 0, 0, 0])])
    rep = ev.replay(d)
    b = rep[rep["file"] == "b"]
    assert not b["alarm"].any()
    # clip b ON from its 2nd decision while a ended ON: b still gets its own onset
    d = pd.concat([clip("a", [0, 0, 1, 1]), clip("b", [1, 1, 0, 0])])
    c = outcome(d)
    assert c.loc["a", "n_episodes"] == 1 and c.loc["b", "n_episodes"] == 1
    # row order in the input does not matter (shuffled windows of two clips)
    shuffled = d.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(outcome(shuffled).sort_index(), c.sort_index())


def test_ignore_windows_still_replayed():
    # the real data marks transition windows "ignore"; replay must not drop them. Two above
    # windows, one of them an "ignore" window, still make an alarm.
    d = trial("t", [7.5, 8.0])
    d["target"] = np.where((d["end_s"] > 6.5) & (d["end_s"] <= 7.5), "ignore", "anomaly")
    rep = ev.replay(d)
    assert len(rep) == len(d) and rep["alarm"].any()
    assert outcome(d).loc["t", "outcome"] == "hit"


def test_gate_forces_off():
    d = clip("n", [1, 1, 1, 1, 1, 0])
    d["gate"] = [False, False, True, True, True, False]
    rep = ev.replay(d, gate_col="gate")
    assert rep["decision"].tolist() == [True, True, False, False, False, False]
    assert rep["alarm"].tolist() == [False, True, True, False, False, False]
    assert outcome(d, gate_col="gate").loc["n", "n_episodes"] == 1
    d["gate"] = True
    assert outcome(d, gate_col="gate").loc["n", "n_episodes"] == 0


def test_flag_column_and_hysteresis_columns():
    d = clip("n", [0.6, 0.6, 0.4, 0.1, 0.1])
    d["release_threshold"] = 0.3
    assert ev.replay(d)["alarm"].tolist() == [False, True, True, False, False]
    assert ev.replay(d, release_threshold_col="release_threshold")["alarm"].tolist() == [False, True, True, True, False]
    d["flag"] = [0, 0, 0, 1, 1]
    assert ev.replay(d, flag_col="flag")["alarm"].tolist() == [False, False, False, False, True]


def test_causality():
    rng = np.random.default_rng(0)
    base = trial("t", [])
    base["score"] = rng.random(len(base))
    for cut in [0, 5, 17, 30, 37]:
        changed = base.copy()
        changed.loc[changed.index[cut:], "score"] = rng.random(len(base) - cut)
        for kw in [{}, {"release_m": 2}, {"k": 3, "n": 5}]:
            a, b = ev.replay(base, **kw), ev.replay(changed, **kw)
            for col in ["decision", "alarm", "onset"]:
                assert (a[col].to_numpy()[:cut] == b[col].to_numpy()[:cut]).all(), (cut, kw, col)


def test_duplicate_file_ids_error():
    d = clip("n", [0, 1, 1])
    assert raises(lambda: ev.evaluate_events(pd.concat([d, d])))            # two scorers stacked
    e = d.copy()
    e["session"] = ["S1", "S1", "S2"]                                         # one file, two sessions
    assert raises(lambda: ev.evaluate_events(e))
    assert raises(lambda: ev.evaluate_events(trial("t", []).assign(cue_on_s=np.nan)))  # trial without cue
    assert raises(lambda: ev.evaluate_events(d.drop(columns="threshold")))


def test_missing_class_and_empty_denominator():
    # S2 has no trials and no off clips; S1 has no normal clips
    d = pd.concat([trial("t1", [8.0, 8.5], session="S1"), trial("t2", [], session="S1", label="outlet2", kind="anomaly_outlet"),
                   clip("n2", [0] * 20, session="S2")])
    clips, s = ev.evaluate_events(d)
    get = lambda sess, grp, met: s[(s["session"] == sess) & (s["group"] == grp) & (s["metric"] == met)].iloc[0]
    r = get("S2", "all blockage", "hit")
    assert r["denom"] == 0 and np.isnan(r["value"]) and np.isnan(r["ci_lo"]) and np.isnan(r["ci_hi"])
    r = get("all", "off clips", "fa_per_h")
    assert r["denom"] == 0 and np.isnan(r["value"]) and np.isnan(r["ci_hi"])
    r = get("S1", "normal clips", "fa_per_h")
    assert np.isnan(r["value"])
    assert np.isnan(get("S2", "all blockage", "delay_s")["value"])
    r = get("all", "all blockage", "hit")
    assert (r["count"], r["denom"], r["value"]) == (1, 2, 0.5)
    r = get("all", "blockage excl outlet2", "hit")
    assert (r["count"], r["denom"]) == (1, 1)
    r = get("all", "finger 2", "miss")
    assert (r["count"], r["denom"]) == (1, 1)
    r = get("S2", "normal clips", "fa_per_h")
    assert r["count"] == 0 and r["value"] == 0.0 and r["denom"] == 10 / 3600
    assert set(s["session"]) == {"all", "S1", "S2"}


def test_intervals():
    assert abs(ev.poisson_upper(0, 3.0) - 1.0) < 0.01                       # 0 events in 3 h -> ~1.0 / h
    assert abs(ev.poisson_upper(0, 1.0) - 2.9957) < 1e-3
    assert np.isnan(ev.poisson_upper(0, 0.0))
    assert ev.clopper_pearson(0, 10)[0] == 0 and ev.clopper_pearson(10, 10)[1] == 1
    lo, hi = ev.clopper_pearson(5, 10)
    assert abs(lo - 0.1871) < 1e-3 and abs(hi - 0.8129) < 1e-3
    assert all(np.isnan(ev.clopper_pearson(0, 0)))


# ----------------------------------------------------------------------------- calibration
def test_threshold_rule_and_choose_c():
    assert calib.threshold_from_c(2.0, [1, 2, 3, 100]) == 5.0
    r = np.arange(1, 1001) / 100.0
    c = calib.choose_c(r, 0.01)
    assert (r > c).mean() <= 0.01 and (r >= c).mean() > 0.01
    assert c == 9.90
    assert calib.choose_c([1, 2, 3], 0.0) == 3
    assert raises(lambda: calib.choose_c([], 0.01))


def test_folds():
    sess = np.array(["S1"] * 3 + ["S2"] * 2 + ["S3"] * 4)
    outs = calib.outer_folds(sess)
    assert [o[0] for o in outs] == ["S1", "S2", "S3"]
    for held, tr, te in outs:
        assert set(sess[te]) == {held} and held not in set(sess[tr]) and len(tr) + len(te) == len(sess)
        inn = calib.inner_folds(sess, tr)
        assert len(inn) == 2
        for ih, itr, ite in inn:
            assert held not in set(sess[itr]) | set(sess[ite]) and set(itr) | set(ite) == set(tr)


def test_nested_never_uses_outer_session():
    rng = np.random.default_rng(1)
    sess = np.repeat(["S1", "S2", "S3", "S4", "S5", "S6"], 50)
    normal = rng.random(sess.size) < 0.8
    x = rng.normal(size=sess.size) + (sess == "S6")
    fits, calls = [], []

    def fit(idx):
        fits.append(np.asarray(idx))
        mu, fid = x[idx].mean(), len(fits) - 1

        def scorer(j):
            calls.append((fid, np.asarray(j)))
            return np.abs(x[j] - mu) + 1e-3
        return scorer

    for outer in np.unique(sess):
        fits.clear(); calls.clear()
        r = calib.nested_fold(fit, sess, normal, outer, 0.01)
        assert len(fits) == 6                                               # 5 inner fits + 1 refit
        for f in fits:
            assert outer not in set(sess[f]) and normal[f].all()
        assert outer not in set(sess[r["inner"]["row"]])
        assert set(r["inner"]["inner_session"]) == set(np.unique(sess)) - {outer}
        final = len(fits) - 1
        outer_calls = [(fid, j) for fid, j in calls if outer in set(sess[j])]
        assert len(outer_calls) == 1 and outer_calls[0][0] == final             # only the final evaluation
        assert set(outer_calls[0][1]) == set(np.flatnonzero(sess == outer))
        assert r["threshold"] == r["c"] * r["train_median"]
    out = calib.nested_loso(fit, sess, normal, 0.01)
    assert not np.isnan(out["scores"]).any() and len(out["folds"]) == 6
    assert (out["outer_fold"] == np.searchsorted(np.unique(sess), sess)).all()


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passed")
