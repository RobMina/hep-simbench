"""hepsimbench.split: the distribution / response split of a light-per-energy difference, on synthetic hits.

The split must close exactly, put a pure response change in the response term and a pure change of the hit-energy
spectrum in the distribution term, and its event-clustered jackknife errors must match the delta method and the
spread over independent toy samples."""
import json

import numpy as np
import pytest

from hepsimbench import paired, split as SP

EDGES = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, np.inf])
BINS = {"energy": EDGES}


def toy(rng, n_events=300, hot=0.2, hot_gain=1.0, gain=10.0, events=None):
    """Hits of n_events events: soft hits plus a fraction `hot` of hard ones; light = gain x energy x a saturation
    factor x noise, the hard hits' light scaled by hot_gain. Same event ids as `events` when given."""
    ev = np.arange(n_events) if events is None else np.asarray(events)
    n_hits = rng.poisson(12, ev.size) + 1
    e_id = np.repeat(ev, n_hits)
    m = e_id.size
    is_hot = rng.random(m) < hot
    energy = np.where(is_hot, 20.0 + rng.exponential(30.0, m), rng.exponential(2.0, m))
    distance = rng.uniform(0.0, 400.0, m)
    light = gain * energy / (1 + energy / 200.0) * np.exp(-distance / 800.0) * rng.gamma(50.0, 1 / 50.0, m)
    light = np.where(is_hot, hot_gain * light, light)
    adc = np.minimum(light * 3.0, 4095.0)
    return {"event": e_id, "energy": energy, "light": light, "distance": distance, "adc": adc}


def _pair(seed=1, **cand):
    rng = np.random.default_rng(seed)
    return toy(rng), toy(rng, **cand)


@pytest.mark.parametrize("bins", [BINS, {"energy": EDGES, "distance": np.arange(0.0, 401.0, 40.0)}])
def test_split_closes_exactly(bins):
    ref, cand = _pair(2, hot=0.3, hot_gain=0.9)
    r = SP.split(ref, cand, bins)
    assert abs(r["closure"]) < 1e-12
    assert r["distribution"] + r["response"] == pytest.approx(r["ratio"] - 1, abs=1e-12)
    assert r["R_ref"] == pytest.approx(ref["light"].sum() / ref["energy"].sum(), rel=1e-12)
    assert r["R_cand"] == pytest.approx(cand["light"].sum() / cand["energy"].sum(), rel=1e-12)
    assert r["difference"] == pytest.approx(r["R_cand"] - r["R_ref"], rel=1e-12)


def test_closure_by_hand():
    # two cells of a variable x: ref s = (1/4, 3/4), r = (2, 1); cand s = (1/2, 1/2), r = (2, 1/2). R is 5/4 in both,
    # yet the candidate has more energy in the high-response cell (+1/4) and less light there (-1/4)
    ref = {"event": [0, 0, 1], "x": [0.5, 1.5, 0.5], "energy": [1.0, 6.0, 1.0], "light": [2.0, 6.0, 2.0]}
    cand = {"event": [0, 0, 1, 1], "x": [0.5, 1.5, 0.5, 1.5], "energy": [1.0, 1.0, 1.0, 1.0],
            "light": [2.0, 0.5, 2.0, 0.5]}
    r = SP.split(ref, cand, {"x": [0, 1, 2]}, errors=False)
    assert r["R_ref"] == pytest.approx(1.25) and r["R_cand"] == pytest.approx(1.25) and r["ratio"] == pytest.approx(1)
    assert r["distribution"] == pytest.approx(0.25 / 1.25) and r["response"] == pytest.approx(-0.25 / 1.25)
    assert abs(r["closure"]) < 1e-15


def test_a_response_change_goes_to_the_response_term():
    # the same hits with the hard hits' light down 10 %: the distribution term is exactly zero
    rng = np.random.default_rng(3)
    ref = toy(rng)
    cand = dict(ref, light=np.where(ref["energy"] >= 20.0, 0.9 * ref["light"], ref["light"]))
    r = SP.split(ref, cand, BINS)
    assert r["distribution"] == pytest.approx(0.0, abs=1e-14)
    assert r["response"] == pytest.approx(r["ratio"] - 1, abs=1e-14) and r["response"] < -0.02
    assert r["energy_ratio"] == pytest.approx(1.0) and r["energy_ratio_se"] == pytest.approx(0.0, abs=1e-12)


def test_a_spectrum_change_goes_to_the_distribution_term():
    # fewer hard hits at the same light per energy in each cell: response ~ 0 within errors, distribution off zero
    ref, cand = _pair(4, hot=0.1)
    r = SP.split(ref, cand, BINS)
    assert abs(r["response"]) < 4 * r["response_se"]
    assert abs(r["distribution"]) > 5 * r["distribution_se"]


def test_empty_cells_take_the_other_arms_response():
    ref = {"event": [0, 1], "energy": [1.0, 7.0], "light": [3.0, 7.0]}
    cand = {"event": [0, 1], "energy": [1.0, 30.0], "light": [3.0, 15.0]}
    r = SP.split(ref, cand, {"energy": [0, 5, 10, np.inf]}, errors=False)
    assert r["ref_share_without_cand"] == pytest.approx(7 / 8)
    assert r["cand_share_without_ref"] == pytest.approx(30 / 31)
    assert abs(r["closure"]) < 1e-15
    # the cells each arm has alone carry no response difference: the whole change is distribution
    assert r["response"] == pytest.approx(0.0, abs=1e-15)


def test_jackknife_matches_the_delta_method():
    ref, cand = _pair(5, hot=0.25, hot_gain=0.95)
    r = SP.split(ref, cand, BINS)
    n = 300
    t = [np.bincount(h["event"], h[k], n) for h in (ref, cand) for k in ("energy", "light")]
    Es, Ps, Ed, Pd = (x.sum() for x in t)
    theta = (Pd / Ed) / (Ps / Es)
    u = theta * (t[3] / Pd - t[2] / Ed - t[1] / Ps + t[0] / Es)
    assert r["ratio_se"] == pytest.approx(np.sqrt(paired.batch_var(u)), rel=0.03)
    # the light and energy ratios use the paired ratio-of-sums estimator over events
    q = paired.paired_ratio(t[1], t[3])
    assert r["light_ratio"] == pytest.approx(q["ratio"]) and r["light_ratio_se"] == pytest.approx(q["ratio_se"])


def test_jackknife_matches_a_brute_force_leave_one_out():
    rng = np.random.default_rng(6)
    ref, cand = toy(rng, n_events=25), toy(rng, n_events=25, hot=0.4)
    r = SP.split(ref, cand, BINS)
    keep = lambda h, g: {k: v[h["event"] != g] for k, v in h.items()}  # noqa: E731
    reps = np.array([[SP.split(keep(ref, g), keep(cand, g), BINS, errors=False)[k]
                      for k in ("distribution", "response", "ratio")] for g in range(25)])
    se = paired.jackknife_se(reps)
    assert [r["distribution_se"], r["response_se"], r["ratio_se"]] == pytest.approx(list(se), rel=1e-9)


def test_errors_cover_the_spread_over_toys():
    rng = np.random.default_rng(7)
    vals, ses = [], []
    for _ in range(60):
        r = SP.split(toy(rng, n_events=150), toy(rng, n_events=150, hot=0.25, hot_gain=0.95), BINS)
        vals.append([r["distribution"], r["response"]])
        ses.append([r["distribution_se"], r["response_se"]])
    spread, mean_se = np.std(vals, axis=0, ddof=1), np.mean(ses, axis=0)
    # independent arms here (not paired): the per-event jackknife still estimates their spread
    assert mean_se == pytest.approx(spread, rel=0.3)


def test_paired_events_shrink_the_error():
    # the candidate is the reference with a small light change: correlated arms give a far smaller error
    rng = np.random.default_rng(8)
    ref = toy(rng)
    cand = dict(ref, light=ref["light"] * rng.gamma(400.0, 1 / 400.0, ref["light"].size))
    other = toy(rng)
    assert SP.split(ref, cand, BINS)["ratio_se"] < 0.3 * SP.split(ref, other, BINS)["ratio_se"]


def test_summarise_strata_tables_and_json():
    rng = np.random.default_rng(9)
    ref, cand = toy(rng), toy(rng, hot_gain=0.9)
    true_e = rng.uniform(0.0, 3000.0, 300)
    s = SP.summarise(ref, cand, BINS, strata=(np.arange(300), true_e, [0, 1000, 2000, 3000]),
                     per_bin=("energy", EDGES), tail_cut=("adc", 900.0))
    strata = {k: v for k, v in s["split"].items() if k != "all"}
    assert list(strata) == ["0-1000", "1000-2000", "2000-3000"]
    assert sum(v["events"] for v in strata.values()) == 300
    for v in s["split"].values():
        assert abs(v["closure"]) < 1e-12
    rows = s["by_bin"]["ref"]
    assert len(rows) == len(EDGES) - 1 and sum(r["energy_share"] for r in rows) == pytest.approx(1.0)
    assert sum(r["hits_per_event"] for r in rows) == pytest.approx(ref["event"].size / 300)
    assert s["tail"]["ref"]["hits_per_event"] > 0 and "q50" in s["tail"]["ref"]["energy_quantiles"]
    json.dumps(s, allow_nan=False)


def test_summarise_refuses_events_outside_the_strata():
    ref, cand = _pair(10)
    with pytest.raises(ValueError, match="outside"):
        SP.summarise(ref, cand, BINS, strata=(np.arange(300), np.full(300, 5000.0), [0, 1000]))
    with pytest.raises(ValueError, match="missing from the strata"):
        SP.summarise(ref, cand, BINS, strata=(np.arange(200), np.zeros(200), [0, 1000]))


def test_input_checks():
    ref, cand = _pair(11)
    with pytest.raises(ValueError, match="lack"):
        SP.split({"event": [0], "energy": [1.0]}, cand, BINS)
    with pytest.raises(ValueError, match="no energy"):
        SP.split(dict(ref, energy=np.where(np.arange(ref["energy"].size) == 0, 0.0, ref["energy"])), cand, BINS)
    with pytest.raises(ValueError, match="non-negative"):
        SP.split(dict(ref, light=-ref["light"]), cand, BINS)
    with pytest.raises(ValueError, match="increasing"):
        SP.split(ref, cand, {"energy": [0, 2, 1]})
    with pytest.raises(ValueError, match="lack"):
        SP.split(ref, cand, {"x": [0, 1]})


def test_jackknife_across_chunks_and_one_arm_events(monkeypatch):
    # three events per chunk; events 0-4 only in the reference, 25-29 only in the candidate
    monkeypatch.setattr(SP, "_CHUNK_ELEMENTS", 3 * (len(EDGES) - 1))
    rng = np.random.default_rng(13)
    ref, cand = toy(rng, events=np.arange(0, 25)), toy(rng, events=np.arange(5, 30), hot=0.4)
    r = SP.split(ref, cand, BINS)
    assert r["events_with_hits"] == 30
    keep = lambda h, g: {k: v[h["event"] != g] for k, v in h.items()}  # noqa: E731
    reps = np.array([[SP.split(keep(ref, g), keep(cand, g), BINS, errors=False)[k]
                      for k in ("distribution", "response", "ratio")] for g in range(30)])
    se = paired.jackknife_se(reps)
    assert [r["distribution_se"], r["response_se"], r["ratio_se"]] == pytest.approx(list(se), rel=1e-9)


def test_mixed_integer_event_ids_stay_distinct():
    ids = np.array([2**60 + 1, 2**60 + 3])
    ref = {"event": ids.astype(np.int64), "energy": [1.0, 2.0], "light": [1.0, 2.0]}
    cand = {"event": ids.astype(np.uint64), "energy": [1.0, 2.0], "light": [1.0, 3.0]}
    assert SP.split(ref, cand, BINS)["events_with_hits"] == 2
    with pytest.raises(ValueError, match="types"):
        SP.split(dict(ref, event=np.array(["a", "b"])), cand, BINS)


def test_stratum_and_quantile_names_are_distinct():
    ref = {"event": [0, 1, 2], "energy": [1.0, 2.0, 3.0], "light": [1.0, 2.0, 3.0], "adc": [10.0, 20.0, 30.0]}
    s = SP.summarise(ref, ref, BINS, strata=([0, 1, 2], [1e6, 1e6 + 1, 1e6 + 1.5], [1e6, 1e6 + 1, 1e6 + 2]),
                     errors=False)
    assert set(s["split"]) == {"all", "1000000-1000001", "1000001-1000002"}
    t = SP.tail(ref, "adc", 0.0, quantiles=(0.25, 0.999, 1.0))
    assert list(t["energy_quantiles"]) == ["q25", "q99.9", "q100"]
    assert set(SP.tail(ref, "adc", 1e9)) == set(t)


def test_one_event_has_no_error():
    h = {"event": [0, 0], "energy": [1.0, 30.0], "light": [2.0, 20.0]}
    r = SP.split(h, h, BINS)
    assert r["ratio"] == 1.0 and r["ratio_se"] is None and r["distribution"] == 0.0
