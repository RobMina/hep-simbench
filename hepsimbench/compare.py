"""Parent-vs-candidate comparison of two submissions scored against one reference.

A fast simulation changes commit by commit; each candidate is scored with :func:`hepsimbench.score.score` against
the same reference as its parent. This module lines the two score results up histogram by histogram, per workflow and
dtype, applies one flag rule to both and labels each histogram:

- ``regression``: unflagged in the parent, flagged in the candidate;
- ``recovered``: flagged in the parent, unflagged in the candidate;
- ``flagged``: flagged in both; ``ok``: flagged in neither;
- ``only_in_parent`` / ``only_in_candidate``: the histogram is scored on one side only (two results of one
  reference have the same histograms, so this points at different references or a changed reference).

The rule (default: chi2/ndf > 2 and p < 1e-3) is applied to the statistics each score result holds, so it can be
changed after scoring. With ``use_floor`` the chi2/ndf threshold is raised to each row's own reseeded-stock threshold
to 3 x each row's reseeded-stock floor where the row has one (the floor part of the scorer's max(2, 3 x floor)). A
histogram with no statistic (empty in both arms) is never flagged.

An arm (workflow, dtype) scored on one side only has no histogram labels: an arm the parent scored and the candidate
did not (absent, or listed under the score result's "missing" with its reason) is a *lost arm* and counts against
the candidate like a regression; one only the candidate scored is a gained arm. Yields and validity are reported
side by side but carry no label: compare validity_score (or the per-arm validity) to gate on them.

    python -m hepsimbench.compare PARENT_SCORES.json CANDIDATE_SCORES.json [--out cmp.json] [--chi2ndf 2] [--p 1e-3]
        [--use-floor] [--fail-on-regression]

The result is JSON-able: nonfinite statistics (chi2/ndf of a histogram empty in one arm only) are None, with the
statistic's ``kind`` kept.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

__all__ = ["is_flagged", "compare", "LABELS"]

CHI2NDF = 2.0
P_MAX = 1e-3
LABELS = ("regression", "recovered", "flagged", "ok", "only_in_parent", "only_in_candidate")


def _num(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def is_flagged(row: dict, chi2ndf: float = CHI2NDF, p: float = P_MAX, use_floor: bool = False) -> bool:
    """chi2/ndf above the threshold and p below p, for one histogram row of a score result."""
    c, pv = row.get("chi2ndf"), row.get("p")
    if c is None or pv is None or (isinstance(c, float) and math.isnan(c)):
        return False
    thr = chi2ndf
    if use_floor and row.get("floor") is not None:
        thr = max(thr, 3.0 * float(row["floor"]))
    return bool(float(c) > thr and float(pv) < p)


def _load(s) -> dict:
    if isinstance(s, (str, Path)):
        s = json.loads(Path(s).read_text())
    if not isinstance(s, dict) or not isinstance(s.get("workflows"), dict):
        raise ValueError("a score result (hepsimbench.score.score) with a 'workflows' mapping is needed")
    return s


def _side(row: dict, rule: dict) -> dict:
    return {"chi2ndf": _num(row.get("chi2ndf")), "ndf": row.get("ndf"), "p": _num(row.get("p")),
            "kind": row.get("kind"), "flag": is_flagged(row, **rule)}


def _label(fp: bool | None, fc: bool | None) -> str:
    if fp is None:
        return "only_in_candidate"
    if fc is None:
        return "only_in_parent"
    return {(False, True): "regression", (True, False): "recovered", (True, True): "flagged",
            (False, False): "ok"}[(fp, fc)]


def _arm(par: dict, cand: dict, rule: dict) -> dict:
    hp = {r["hist"]: r for r in par.get("hists", [])}
    hc = {r["hist"]: r for r in cand.get("hists", [])}
    rows = []
    for key in sorted(set(hp) | set(hc)):
        sp = _side(hp[key], rule) if key in hp else None
        sc = _side(hc[key], rule) if key in hc else None
        d = None
        if sp and sc and sp["chi2ndf"] is not None and sc["chi2ndf"] is not None:
            d = sc["chi2ndf"] - sp["chi2ndf"]
        rows.append({"hist": key, "parent": sp, "candidate": sc, "delta_chi2ndf": d,
                     "label": _label(sp and sp["flag"], sc and sc["flag"])})
    counts = {k: sum(r["label"] == k for r in rows) for k in LABELS}
    def side(name, res):
        return {"n_hists": sum(r[name] is not None for r in rows),
                "n_flagged": sum(r[name]["flag"] for r in rows if r[name] is not None),
                "validity": _num(res.get("validity"))}

    return {"status": "compared", "parent": side("parent", par), "candidate": side("candidate", cand),
            "counts": counts, "hists": rows}


def compare(parent, candidate, *, chi2ndf: float = CHI2NDF, p: float = P_MAX, use_floor: bool = False) -> dict:
    """Per workflow and dtype, per histogram: both chi2/ndf and p, the flags under one rule and the label.

    parent, candidate: score results (dicts, or paths of score JSON files) against the same reference. Returns
    {"rule", "arms": {workflow: {dtype: arm}}, "counts", "regressions", "recovered", "lost_arms", "gained_arms",
    "validity_score"}; a compared arm holds per-side n_hists / n_flagged / validity, its label counts and "hists"
    rows {hist, parent, candidate, delta_chi2ndf, label}; an arm on one side only holds its status
    ("only_in_parent" or "only_in_candidate") and the other side's "missing" reason, if any. regressions and
    recovered list {workflow, dtype, hist} with both chi2/ndf; lost_arms and gained_arms list {workflow, dtype,
    reason}.
    """
    if not (chi2ndf >= 0 and math.isfinite(chi2ndf)):
        raise ValueError("chi2ndf threshold must be finite and >= 0")
    if not 0 < p <= 1:
        raise ValueError("p threshold must be in (0, 1]")
    P, C = _load(parent), _load(candidate)
    rule = {"chi2ndf": float(chi2ndf), "p": float(p), "use_floor": bool(use_floor)}
    arms: dict = {}
    counts = {k: 0 for k in LABELS}
    lists: dict = {"regression": [], "recovered": [], "lost": [], "gained": []}
    mp, mc = P.get("missing") or {}, C.get("missing") or {}
    for w in sorted(set(P["workflows"]) | set(C["workflows"])):
        wp, wc = P["workflows"].get(w) or {}, C["workflows"].get(w) or {}
        arms[w] = {}
        for dt in sorted(set(wp) | set(wc)):
            if dt not in wc or dt not in wp:
                lost = dt not in wc
                why = (mc if lost else mp).get(w, {}).get(dt)
                arms[w][dt] = {"status": "only_in_parent" if lost else "only_in_candidate", "missing_reason": why}
                lists["lost" if lost else "gained"].append({"workflow": w, "dtype": dt, "reason": why})
                continue
            a = arms[w][dt] = _arm(wp[dt], wc[dt], rule)
            for k, n in a["counts"].items():
                counts[k] += n
            for r in a["hists"]:
                if r["label"] in lists:
                    lists[r["label"]].append({"workflow": w, "dtype": dt, "hist": r["hist"],
                                              "parent_chi2ndf": r["parent"]["chi2ndf"],
                                              "candidate_chi2ndf": r["candidate"]["chi2ndf"],
                                              "candidate_kind": r["candidate"]["kind"]})
    return {"rule": rule, "arms": arms, "counts": counts, "regressions": lists["regression"],
            "recovered": lists["recovered"], "lost_arms": lists["lost"], "gained_arms": lists["gained"],
            "validity_score": {"parent": _num(P.get("validity_score")), "candidate": _num(C.get("validity_score"))}}


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3g}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hepsimbench.compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("parent", type=Path, help="score JSON of the parent")
    ap.add_argument("candidate", type=Path, help="score JSON of the candidate")
    ap.add_argument("--out", type=Path, help="write the comparison JSON here")
    ap.add_argument("--chi2ndf", type=float, default=CHI2NDF, help="flag when chi2/ndf is above this (default 2)")
    ap.add_argument("--p", type=float, default=P_MAX, help="and p is below this (default 1e-3)")
    ap.add_argument("--use-floor", action="store_true", help="raise the threshold to 3 x each row's floor")
    ap.add_argument("--fail-on-regression", action="store_true",
                    help="exit 1 when any histogram regressed or an arm the parent scored is missing")
    a = ap.parse_args(argv)
    try:
        r = compare(a.parent, a.candidate, chi2ndf=a.chi2ndf, p=a.p, use_floor=a.use_floor)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, allow_nan=False))
    for w, by in r["arms"].items():
        for dt, arm in by.items():
            if arm["status"] != "compared":
                why = f" ({arm['missing_reason']})" if arm.get("missing_reason") else ""
                print(f"{w}/{dt}: {arm['status']}{why}")
                continue
            c = {k: v for k, v in arm["counts"].items() if v}
            print(f"{w}/{dt}: flagged {arm['parent']['n_flagged']} -> {arm['candidate']['n_flagged']}  {c}")
            for h in arm["hists"]:
                if h["label"] in ("regression", "recovered"):
                    print(f"  {h['label']:>10}  {h['hist']}  chi2/ndf {_fmt(h['parent']['chi2ndf'])} -> "
                          f"{_fmt(h['candidate']['chi2ndf'])}")
    return 1 if a.fail_on_regression and (r["regressions"] or r["lost_arms"]) else 0


if __name__ == "__main__":
    sys.exit(main())
