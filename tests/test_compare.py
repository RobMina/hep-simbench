"""hepsimbench.compare: parent-vs-candidate labels on hand-built score results and on the synthetic example."""
import json
import math

import pytest

from hepsimbench import compare as CMP
from hepsimbench import score as S
from hepsimbench import synthetic


def row(hist, chi2ndf, p, floor=None, kind="same_events"):
    return {"hist": hist, "chi2": None if chi2ndf is None else chi2ndf * 10, "ndf": 10, "chi2ndf": chi2ndf, "p": p,
            "kind": kind, "floor": floor, "threshold": 2.0 if floor is None else max(2.0, 3 * floor), "flag": False}


def result(arms, validity=1.0):
    return {"workflows": {w: {dt: {"hists": rows, "validity": validity, "n_hists": len(rows)}
                              for dt, rows in by.items()} for w, by in arms.items()},
            "validity_score": validity}


PARENT = result({"W": {"float32": [row("a", 1.0, 0.4), row("b", 5.0, 1e-6), row("c", 4.0, 1e-5),
                                   row("d", 1.1, 0.3), row("gone", 1.0, 0.5), row("empty", None, None)],
                       "float64": [row("a", 1.0, 0.4)]},
                 "Wp": {"float32": [row("a", 1.0, 0.5)]}})
CAND = result({"W": {"float32": [row("a", 3.0, 1e-4), row("b", 1.2, 0.2), row("c", 6.0, 1e-9),
                                 row("d", 2.5, 0.01), row("new", 9.0, 0.0), row("empty", None, None)]},
               "Wc": {"float64": [row("x", 9.0, 0.0)]}})


def test_labels():
    r = CMP.compare(PARENT, CAND)
    arm = r["arms"]["W"]["float32"]
    labels = {h["hist"]: h["label"] for h in arm["hists"]}
    # a: unflagged -> chi2/ndf 3, p 1e-4: regression. b: recovered. c: flagged in both. d: chi2/ndf 2.5 but p 0.01: ok
    assert labels == {"a": "regression", "b": "recovered", "c": "flagged", "d": "ok", "gone": "only_in_parent",
                      "new": "only_in_candidate", "empty": "ok"}
    assert [x["hist"] for x in r["regressions"]] == ["a"] and [x["hist"] for x in r["recovered"]] == ["b"]
    assert r["regressions"][0]["parent_chi2ndf"] == 1.0 and r["regressions"][0]["candidate_chi2ndf"] == 3.0
    assert arm["parent"]["n_flagged"] == 2 and arm["candidate"]["n_flagged"] == 3
    assert arm["parent"]["n_hists"] == 6 and arm["candidate"]["n_hists"] == 6
    assert next(h for h in arm["hists"] if h["hist"] == "c")["delta_chi2ndf"] == pytest.approx(2.0)
    assert r["counts"]["regression"] == 1 and r["counts"]["recovered"] == 1 and r["counts"]["flagged"] == 1


def test_arm_status():
    cand = dict(CAND, missing={"W": {"float64": "W: no float64 arm"}})
    r = CMP.compare(PARENT, cand)
    assert r["arms"]["W"]["float64"] == {"status": "only_in_parent", "missing_reason": "W: no float64 arm"}
    assert r["arms"]["Wp"]["float32"] == {"status": "only_in_parent", "missing_reason": None}
    assert r["arms"]["Wc"]["float64"] == {"status": "only_in_candidate", "missing_reason": None}
    assert {(x["workflow"], x["dtype"]) for x in r["lost_arms"]} == {("W", "float64"), ("Wp", "float32")}
    assert [(x["workflow"], x["dtype"]) for x in r["gained_arms"]] == [("Wc", "float64")]


def test_configurable_rule():
    # a looser p cut makes d (chi2/ndf 2.5, p 0.01) a regression; a higher chi2/ndf cut turns a into ok
    assert "d" in {x["hist"] for x in CMP.compare(PARENT, CAND, p=0.05)["regressions"]}
    r = CMP.compare(PARENT, CAND, chi2ndf=3.5)
    labels = {h["hist"]: h["label"] for h in r["arms"]["W"]["float32"]["hists"]}
    assert labels["a"] == "ok" and labels["b"] == "recovered"
    assert r["rule"] == {"chi2ndf": 3.5, "p": 1e-3, "use_floor": False}
    with pytest.raises(ValueError):
        CMP.compare(PARENT, CAND, p=0.0)
    with pytest.raises(ValueError):
        CMP.compare(PARENT, CAND, chi2ndf=math.inf)


def test_floor_threshold():
    par = result({"W": {"float32": [row("a", 1.0, 0.4, floor=4.0 / 3)]}})
    cand = result({"W": {"float32": [row("a", 3.0, 1e-4, floor=4.0 / 3)]}})
    assert CMP.compare(par, cand)["regressions"]
    assert not CMP.compare(par, cand, use_floor=True)["regressions"]
    # without a floor, use_floor keeps a threshold below the scorer's 2
    par = result({"W": {"float32": [row("a", 1.0, 0.4)]}})
    cand = result({"W": {"float32": [row("a", 1.8, 1e-5)]}})
    assert CMP.compare(par, cand, chi2ndf=1.5, use_floor=True)["regressions"]


def test_infinite_chi2ndf_is_flagged_and_json_safe():
    par = result({"W": {"float32": [row("a", 1.0, 0.4)]}})
    cand = result({"W": {"float32": [row("a", math.inf, 0.0, kind="one_empty")]}})
    r = CMP.compare(par, cand)
    assert r["regressions"][0]["candidate_chi2ndf"] is None and r["regressions"][0]["candidate_kind"] == "one_empty"
    json.dumps(r, allow_nan=False)


def test_bad_input():
    with pytest.raises(ValueError, match="workflows"):
        CMP.compare({}, CAND)


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = synthetic.write(tmp_path_factory.mktemp("cmp"))
    ref = root / "reference"
    out = {}
    for name in ("good", "shifted"):
        res = S.score(root / "submissions" / name, ref)
        p = tmp_path_factory.mktemp(name) / "scores.json"
        p.write_text(json.dumps(res))
        out[name] = p
    return out


def test_synthetic_good_to_shifted_and_back(scored):
    fwd = CMP.compare(scored["good"], scored["shifted"])
    back = CMP.compare(scored["shifted"], scored["good"])
    same = CMP.compare(scored["good"], scored["good"])
    assert fwd["regressions"] and not fwd["recovered"]
    assert {(x["workflow"], x["dtype"], x["hist"]) for x in fwd["regressions"]} == \
           {(x["workflow"], x["dtype"], x["hist"]) for x in back["recovered"]}
    assert not same["regressions"] and not same["recovered"]
    assert set(fwd["arms"]) == set(json.loads(scored["good"].read_text())["workflows"])
    for by in fwd["arms"].values():
        assert set(by) == {"float32", "float64"}
    json.dumps(fwd, allow_nan=False)


def test_cli(scored, tmp_path, capsys):
    out = tmp_path / "cmp.json"
    assert CMP.main([str(scored["good"]), str(scored["shifted"]), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["regressions"]
    assert "regression" in capsys.readouterr().out
    assert CMP.main([str(scored["good"]), str(scored["shifted"]), "--fail-on-regression"]) == 1
    assert CMP.main([str(scored["good"]), str(scored["good"]), "--fail-on-regression"]) == 0
    assert CMP.main([str(tmp_path / "missing.json"), str(scored["good"])]) == 2
    # an arm the candidate lost fails the gate with no histogram regression
    good = json.loads(scored["good"].read_text())
    w = sorted(good["workflows"])[0]
    lost = dict(good, workflows={**good["workflows"], w: {"float32": good["workflows"][w]["float32"]}},
                missing={w: {"float64": "crashed"}})
    p = tmp_path / "lost.json"
    p.write_text(json.dumps(lost))
    assert CMP.main([str(scored["good"]), str(p), "--fail-on-regression"]) == 1
    assert "only_in_parent (crashed)" in capsys.readouterr().out
