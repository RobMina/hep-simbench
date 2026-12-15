"""Split of a fast-vs-reference difference in light per unit energy into a distribution and a response term.

The hits of both arms come from the same generated events. Each hit carries the id of its event, the light it gave
(photoelectrons, ADC counts, ...) and the energy that made it (visible or deposited energy), plus any per-hit
variables to bin in (the hit's own energy, its distance to the readout, its depth, ...). Binned in cells c of those
variables, with s_c a cell's share of an arm's energy and r_c the cell's light per energy, the light per energy of an
arm is R = sum_c s_c r_c (= total light / total energy), and

    R_cand - R_ref = sum_c (s_cand - s_ref) r_ref  +  sum_c s_cand (r_cand - r_ref)

exactly: the *distribution* term (the candidate's energy shares at the reference's response) and the *response* term
(the light per energy at a fixed cell). A cell empty in one arm takes the other arm's r (the identity holds for any
value; each arm's energy share in such cells is reported). When the fast arm loses light in its hottest hits, the
split says whether it makes too few hot hits (distribution) or too little light in them (response).

Uncertainties are event-clustered and paired: a delete-one-event jackknife (:func:`hepsimbench.paired.jackknife_se`)
in which an event leaves both arms at once, evaluated in closed form from the per-event cell sums (no refits), and the
total light and energy ratios with the paired ratio-of-sums estimator (:func:`hepsimbench.paired.paired_ratio`).

Hits are a mapping of equal-length 1-D arrays with the keys ``event``, ``energy`` and ``light`` and any binning
variables, e.g. ``{"event": ev, "energy": e, "light": pe, "distance": d}``; ``bins`` maps binning-variable names (any
key of the hits, ``energy`` included) to bin edges, e.g. ``{"energy": [0, 1, 2, 5, 10, 20, np.inf]}``. Values outside
the edges go to the first or last bin. Energies and light must be finite and non-negative, and a hit with light must
have energy.

- :func:`split`: R per arm, their ratio and difference, the distribution and response terms (fractions of R_ref),
  the closure and the jackknife errors;
- :func:`by_bin`: hits per event, energy share and light per energy per bin of one variable;
- :func:`tail`: the hits at or above a threshold of one variable (e.g. the top readout bin);
- :func:`summarise`: the split overall and per stratum of an event-level variable (e.g. the true energy), with
  :func:`by_bin` and :func:`tail` for both arms.

NumPy only; the result is JSON-able (floats, ints, None where undefined).
"""
from __future__ import annotations

import numpy as np

from .paired import cluster_index, jackknife_se, paired_ratio

__all__ = ["cell_index", "split", "by_bin", "tail", "summarise"]

CORE = ("event", "energy", "light")
QUANTILES = (0.25, 0.5, 0.75, 0.9)
_CHUNK_ELEMENTS = 1 << 18   # leave-one-out replicas are built per chunk of events: at most this many cells per chunk


def _f(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _name(x) -> str:
    """Shortest round-trip text of a number (1000.0 -> "1000", 0.25 -> "0.25", inf -> "inf"): distinct for distinct
    values, so stratum and quantile names never collide."""
    t = repr(float(x))
    return t[:-2] if t.endswith(".0") else t


def _events(*ids):
    """Event-id arrays in one dtype. Mixed integer dtypes (int64 and uint64) are cast to one integer type when the
    values allow it; NumPy's own promotion of int64 with uint64 is float64, which merges ids above 2**53."""
    ids = [np.asarray(x) for x in ids]
    if all(x.dtype == ids[0].dtype for x in ids):
        return ids
    if all(x.dtype.kind in "iu" for x in ids):
        big = [x for x in ids if x.size]
        lo = min((int(x.min()) for x in big), default=0)
        hi = max((int(x.max()) for x in big), default=0)
        for t in (np.int64, np.uint64):
            if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
                return [x.astype(t) for x in ids]
    raise ValueError(f"event ids of different types cannot be matched: {sorted({str(x.dtype) for x in ids})}")


def _hits(h, keys=()) -> dict:
    """The hits as float/label arrays of equal length; refuses a missing key, bad shapes and unphysical values."""
    need = tuple(CORE) + tuple(k for k in keys if k not in CORE)
    missing = [k for k in need if k not in h]
    if missing:
        raise ValueError(f"hits lack {missing}")
    out = {"event": np.asarray(h["event"])}
    for k in need[1:]:
        out[k] = np.asarray(h[k], float)
    n = out["event"].shape
    if len(n) != 1 or any(v.shape != n for v in out.values()):
        raise ValueError("hits must be 1-D arrays of one length")
    e, li = out["energy"], out["light"]
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(li))) or np.any(e < 0) or np.any(li < 0):
        raise ValueError("energy and light must be finite and non-negative")
    if np.any((li > 0) & (e == 0)):
        raise ValueError("a hit with light has no energy: its light would not enter R = sum_c s_c r_c")
    for k in keys:
        if k not in CORE and np.any(np.isnan(out[k])):
            raise ValueError(f"{k}: NaN values cannot be binned")
    return out


def _edges(name, edges) -> np.ndarray:
    e = np.asarray(edges, float)
    if e.ndim != 1 or e.size < 2 or np.any(np.isnan(e)) or np.any(np.diff(e) <= 0):
        raise ValueError(f"{name}: edges must be at least two strictly increasing values")
    return e


def _bin(x, edges) -> np.ndarray:
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def cell_index(hits, bins) -> tuple[np.ndarray, int]:
    """(flat cell index of every hit, number of cells) for ``bins`` {variable: edges}, the first variable slowest."""
    if not bins:
        raise ValueError("bins: at least one binning variable")
    h = _hits(hits, tuple(bins))
    k, n = np.zeros(h["event"].shape, np.int64), 1
    for name, edges in bins.items():
        e = _edges(name, edges)
        k = k * (len(e) - 1) + _bin(h[name], e)
        n *= len(e) - 1
    return k, n


def _terms(es, ps, ed, pd, ns, nd):
    """R per arm, distribution and response (absolute) and the unmatched shares, over the last axis (cells).

    ns, nd: events contributing energy to a cell (an exact emptiness test for leave-one-out sums)."""
    hs, hd = ns > 0, nd > 0
    es, ps = np.where(hs, es, 0.0), np.where(hs, ps, 0.0)
    ed, pd = np.where(hd, ed, 0.0), np.where(hd, pd, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ss = es / es.sum(-1, keepdims=True)
        sd = ed / ed.sum(-1, keepdims=True)
        rs = np.where(hs, ps / np.where(hs, es, 1.0), 0.0)
        rd = np.where(hd, pd / np.where(hd, ed, 1.0), 0.0)
    rs = np.where(hs, rs, rd)            # a cell empty in the reference takes the candidate's response
    rd = np.where(hd, rd, rs)            # and the reverse
    R_s, R_d = (ss * rs).sum(-1), (sd * rd).sum(-1)
    dist, resp = ((sd - ss) * rs).sum(-1), (sd * (rd - rs)).sum(-1)
    only_s, only_d = (ss * (hs & ~hd)).sum(-1), (sd * (hd & ~hs)).sum(-1)
    return R_s, R_d, dist, resp, only_s, only_d


def _report(R_s, R_d, dist, resp):
    """The reported quantities (fractions of R_ref for the terms) from the absolute ones, broadcasting."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"ratio": R_d / R_s, "difference": R_d - R_s, "distribution": dist / R_s, "response": resp / R_s}


def _event_cells(h, cell, inv, ncells):
    """Per (event, cell) entries of one arm: sorted unique keys event * ncells + cell, energy and light sums."""
    key = inv.astype(np.int64) * ncells + cell
    u, j = np.unique(key, return_inverse=True)
    j = j.ravel()
    return u, np.bincount(j, h["energy"], u.size), np.bincount(j, h["light"], u.size)


def _jackknife(ref, cand, ncells, n_events):
    """Delete-one-event replicas of the reported quantities (closed form from per-event cell sums), in chunks."""
    keys = np.concatenate([ref[0], cand[0]])
    u, j = np.unique(keys, return_inverse=True)
    j = j.ravel()
    m = ref[0].size
    v = np.zeros((4, u.size))
    v[0], v[1] = np.bincount(j[:m], ref[1], u.size), np.bincount(j[:m], ref[2], u.size)
    v[2], v[3] = np.bincount(j[m:], cand[1], u.size), np.bincount(j[m:], cand[2], u.size)
    c = np.zeros((2, u.size))           # the entry adds an event to the cell's count when it brings energy
    c[0], c[1] = v[0] > 0, v[2] > 0
    ev, cell = u // ncells, u % ncells
    T = np.stack([np.bincount(cell, x, ncells) for x in v])
    N = np.stack([np.bincount(cell, x, ncells) for x in c])
    chunk = max(1, _CHUNK_ELEMENTS // ncells)
    reps = {k: np.empty(n_events) for k in ("ratio", "difference", "distribution", "response")}
    for g0 in range(0, n_events, chunk):
        g1 = min(g0 + chunk, n_events)
        a, b = np.searchsorted(ev, [g0, g1])
        D = np.zeros((4, g1 - g0, ncells))
        Dn = np.zeros((2, g1 - g0, ncells))
        D[:, ev[a:b] - g0, cell[a:b]] = v[:, a:b]        # keys are unique: one entry per (event, cell)
        Dn[:, ev[a:b] - g0, cell[a:b]] = c[:, a:b]
        R = T[:, None, :] - D
        Nn = N[:, None, :] - Dn
        out = _report(*_terms(R[0], R[1], R[2], R[3], Nn[0], Nn[1])[:4])
        for k in reps:
            reps[k][g0:g1] = out[k]
    return reps


def split(ref, cand, bins, errors: bool = True) -> dict:
    """The light per energy of both arms and the exact distribution / response split of R_cand - R_ref.

    ref, cand: hits (module docstring) on the same events; bins: {variable: edges}. Returns R_ref, R_cand, ratio
    (R_cand / R_ref), difference (R_cand - R_ref), distribution and response (fractions of R_ref, summing to
    ratio - 1), closure ((R_cand - R_ref - distribution term - response term) / R_ref, zero up to rounding), each
    arm's energy share in cells the other arm leaves empty, and with errors=True the delete-one-event jackknife errors
    (``*_se``) and the paired total light
    and energy ratios (cand/ref over events, paired_ratio with event clusters). The jackknife errors are None
    with fewer than two events, and where a leave-one-out replica is undefined: an arm left without energy, or a
    reference left without light (R_ref = 0). Event ids of the two arms are matched by value.
    """
    keys = tuple(bins)
    hs, hd = _hits(ref, keys), _hits(cand, keys)
    hs["event"], hd["event"] = _events(hs["event"], hd["event"])
    if hs["energy"].sum() <= 0 or hd["energy"].sum() <= 0:
        raise ValueError("both arms need energy")
    cs, ncells = cell_index(hs, bins)
    cd, _ = cell_index(hd, bins)
    labels, inv = cluster_index(np.concatenate([hs["event"], hd["event"]]))
    inv = inv.ravel()
    n_events, m = len(labels), hs["event"].size
    S = _event_cells(hs, cs, inv[:m], ncells)
    C = _event_cells(hd, cd, inv[m:], ncells)
    sums = []
    for u, e, li in (S, C):
        cell = u % ncells
        sums += [np.bincount(cell, e, ncells), np.bincount(cell, li, ncells), np.bincount(cell, e > 0, ncells)]
    R_s, R_d, dist, resp, only_s, only_d = _terms(sums[0], sums[1], sums[3], sums[4], sums[2], sums[5])
    rep = _report(R_s, R_d, dist, resp)
    with np.errstate(invalid="ignore", divide="ignore"):
        closure = (R_d - R_s - dist - resp) / R_s
    out = {"events_with_hits": int(n_events), "cells": int(ncells), "R_ref": _f(R_s), "R_cand": _f(R_d),
           **{k: _f(x) for k, x in rep.items()}, "closure": _f(closure),
           "ref_share_without_cand": _f(only_s), "cand_share_without_ref": _f(only_d)}
    if not errors:
        return out
    if n_events >= 2:
        reps = _jackknife(S, C, ncells, n_events)
        for k, r in reps.items():
            out[f"{k}_se"] = _f(jackknife_se(r)) if np.all(np.isfinite(r)) else None
    else:
        out.update({f"{k}_se": None for k in rep})
    tot = np.zeros((4, n_events))
    for i, (h, sl) in enumerate(((hs, slice(None, m)), (hd, slice(m, None)))):
        tot[2 * i] = np.bincount(inv[sl], h["energy"], n_events)
        tot[2 * i + 1] = np.bincount(inv[sl], h["light"], n_events)
    for name, a, b in (("light", tot[1], tot[3]), ("energy", tot[0], tot[2])):
        q = paired_ratio(a, b)
        out[f"{name}_ratio"], out[f"{name}_ratio_se"] = q["ratio"], q["ratio_se"]
    return out


def by_bin(hits, key, edges, n_events=None, mean_of=()) -> list[dict]:
    """Per bin of hits[key]: hits per event, energy share, light per energy and the mean of each variable in mean_of.

    n_events: events behind the hits (default the distinct event ids present)."""
    h = _hits(hits, (key,) + tuple(mean_of))
    e = _edges(key, edges)
    n = len(np.unique(h["event"])) if n_events is None else int(n_events)
    if n <= 0:
        raise ValueError("n_events must be positive")
    b = _bin(h[key], e)
    tot = h["energy"].sum()
    out = []
    for k in range(len(e) - 1):
        sel = b == k
        en = h["energy"][sel].sum()
        row = {"lo": _f(e[k]), "hi": _f(e[k + 1]), "hits_per_event": float(sel.sum() / n),
               "energy_share": _f(en / tot) if tot > 0 else None,
               "light_per_energy": _f(h["light"][sel].sum() / en) if en > 0 else None}
        for v in mean_of:
            row[f"mean_{v}"] = _f(h[v][sel].mean()) if sel.any() else None
        out.append(row)
    return out


def tail(hits, key, threshold, n_events=None, quantiles=QUANTILES) -> dict:
    """The hits with hits[key] >= threshold (e.g. the top readout bin): hits per event, mean light and energy, light
    per energy, quantiles and minimum of their energy."""
    h = _hits(hits, (key,))
    n = len(np.unique(h["event"])) if n_events is None else int(n_events)
    if n <= 0:
        raise ValueError("n_events must be positive")
    sel = h[key] >= threshold
    names = [f"q{_name(round(100 * p, 6))}" for p in quantiles]
    if not sel.any():
        return {"hits_per_event": 0.0, "mean_light": None, "mean_energy": None, "light_per_energy": None,
                "energy_quantiles": {k: None for k in names}, "lowest_energy": None}
    e, li = h["energy"][sel], h["light"][sel]
    q = np.quantile(e, quantiles)
    return {"hits_per_event": float(sel.sum() / n), "mean_light": float(li.mean()), "mean_energy": float(e.mean()),
            "light_per_energy": _f(li.sum() / e.sum()) if e.sum() > 0 else None,
            "energy_quantiles": {k: float(x) for k, x in zip(names, q)}, "lowest_energy": float(e.min())}


def _subset(h, keep) -> dict:
    return {k: v[keep] for k, v in h.items()}


def summarise(ref, cand, bins, *, strata=None, per_bin=None, tail_cut=None, n_events=None, errors=True) -> dict:
    """The split overall and per stratum, with per-bin and tail tables of both arms.

    strata: optional (event_ids, values, edges): an event-level variable (e.g. the true energy of each event) whose
    bins each get their own split (key "lo-hi", with its count of listed events); every listed event must fall inside
    the edges, every hit must belong to a listed event, and n_events defaults to the number listed. per_bin: optional (key, edges) for :func:`by_bin` (default the first
    variable of bins). tail_cut: optional (key, threshold) for :func:`tail`. n_events: events behind the hits
    (default the distinct event ids of both arms).
    """
    keys = tuple(bins) + ((per_bin[0],) if per_bin else ()) + ((tail_cut[0],) if tail_cut else ())
    hs, hd = _hits(ref, keys), _hits(cand, keys)
    hs["event"], hd["event"] = _events(hs["event"], hd["event"])
    res = {"all": split(hs, hd, bins, errors)}
    if strata is not None:
        ids, vals, edges = strata
        ids, vals = np.asarray(ids), np.asarray(vals, float)
        ids, hs["event"], hd["event"] = _events(ids, hs["event"], hd["event"])
        if ids.shape != vals.shape or ids.ndim != 1:
            raise ValueError("strata: event ids and values must be 1-D of one length")
        if len(np.unique(ids)) != ids.size:
            raise ValueError("strata: event ids must be distinct")
        e = _edges("strata", edges)
        inside = (vals >= e[0]) & (vals < e[-1])
        if not inside.all():
            raise ValueError(f"{int((~inside).sum())} events outside the strata edges")
        unlisted = ~np.isin(np.concatenate([hs["event"], hd["event"]]), ids)
        if unlisted.any():
            raise ValueError(f"{int(unlisted.sum())} hits belong to events missing from the strata")
        if n_events is None:
            n_events = ids.size
        b = np.searchsorted(e, vals, side="right") - 1
        for k in range(len(e) - 1):
            ev = ids[b == k]
            if ev.size == 0:
                continue
            ks, kd = np.isin(hs["event"], ev), np.isin(hd["event"], ev)
            name = f"{_name(e[k])}-{_name(e[k + 1])}"
            if not (hs["energy"][ks].sum() > 0 and hd["energy"][kd].sum() > 0):
                res[name] = {"events": int(ev.size), "status": "no_energy_in_an_arm"}
                continue
            res[name] = {**split(_subset(hs, ks), _subset(hd, kd), bins, errors), "events": int(ev.size)}
    if n_events is None:
        n_events = len(np.unique(np.concatenate([hs["event"], hd["event"]])))
    key, edges = per_bin if per_bin else next(iter(bins.items()))
    out = {"split": res, "by_bin": {"variable": key, "ref": by_bin(hs, key, edges, n_events),
                                    "cand": by_bin(hd, key, edges, n_events)}}
    if tail_cut:
        tk, thr = tail_cut
        out["tail"] = {"variable": tk, "threshold": float(thr), "ref": tail(hs, tk, thr, n_events),
                       "cand": tail(hd, tk, thr, n_events)}
    return out
