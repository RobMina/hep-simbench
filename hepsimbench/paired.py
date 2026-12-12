"""Paired statistics of a fast arm against its stock arm on shared units (events or shards).

Both arms see the same generated primaries, so they are correlated unit by unit; every error here is a paired one,
taken from the spread of the per-unit differences (or ratio residuals), never from Poisson counts of each arm alone.
A *unit* is the independent resampling block: an event, a shard, or any cluster of rows given by ``clusters``.

One variance rule runs through the module (:func:`batch_var`): the variance of a sum over ``n`` units estimated from
the units themselves, ``n/(n-1) sum_u (x_u - mean x)^2``. With it:

- :func:`paired_ratio`: ratio of sums R = C/A with the delta-method error ``sqrt(batch_var(c_u A - C a_u)) / A^2``
  (= sqrt(batch_var(c_u - R a_u)) / A, cross-multiplied so proportional integer counts give exactly zero), the
  difference of sums (or per exposure unit) with its paired error; scalar or per bin (trailing axes);
- :func:`paired_mean`: the same for means over rows, cluster-robust when rows are grouped;
- :func:`paired_hist`: per-bin paired chi2 over shards, ``chi2 = sum_b D_b^2 / var_b`` (null mean (S-1)/(S-3));
- :func:`merge_tail`, :func:`paired_shape`: tail-merged per-bin pulls over shards;
- :func:`jackknife_se`, :func:`jackknife`, :func:`jackknife_ratio`: delete-one-group jackknife (the error of a set of
  leave-one-out replicas, a general statistic of a row mask, and the closed-form ratio of sums);
- :func:`bootstrap`: paired row bootstrap of any statistic (the same resampled rows for both arms);
- :func:`bootstrap_shapes`: paired-shard multinomial bootstrap of a ratio and a total-variation shape distance;
- :func:`cdf_shift`: horizontal ECDF shift at reference quantiles with a cluster-robust paired error;
- :func:`clustered_counts`, :func:`clustered_hist`, :func:`paired_sumsq`: histograms whose entries are clustered in
  events (one event fills a bin many times), with the exact clustered second moment ``sum_e n_eb^2`` (counts, or
  summed weights per cluster and bin);
- :func:`shard_hist`, :func:`chi2ndf`, :func:`binomial_ratio`: small helpers shared by the comparisons.

NumPy only (no device twin: these run on host-side outputs after the chain, in either float precision of the fast
arm; inputs are taken as float64).
"""
from __future__ import annotations

import numpy as np

__all__ = ["batch_var", "cluster_index", "cluster_sums", "paired_ratio", "paired_mean", "paired_hist", "merge_tail",
           "paired_shape", "jackknife_se", "jackknife", "jackknife_ratio", "bootstrap", "bootstrap_shapes", "cdf_shift", "clustered_counts",
           "clustered_hist", "paired_sumsq", "chi2ndf", "binomial_ratio"]


# ---------------------------------------------------------------- the variance rule

def batch_var(x, axis=0):
    """Variance of the sum over units of x along ``axis``: n/(n-1) sum_u (x_u - mean x)^2 (n >= 2 units)."""
    x = np.asarray(x, float)
    n = x.shape[axis]
    return n / (n - 1) * ((x - x.mean(axis=axis, keepdims=True)) ** 2).sum(axis=axis)


def cluster_index(groups):
    """(unique group labels, inverse index of each row) for a 1-D array of labels (ints, strings, structured) or a
    2-D integer array with one multi-column label per row (e.g. run, subrun, event), joined through its rows."""
    g = np.asarray(groups)
    if g.ndim == 2:
        from .match import as_void
        u, inv = np.unique(as_void(g), return_inverse=True)
        return u, inv.ravel()
    return np.unique(g, return_inverse=True)


def cluster_sums(x, inverse, n=None):
    """Per-cluster sums of x (rows on axis 0) for the inverse index of :func:`cluster_index`."""
    x = np.asarray(x, float)
    inverse = np.asarray(inverse).ravel()
    n = int(inverse.max()) + 1 if n is None and inverse.size else (n or 0)
    if x.ndim == 1:
        return np.bincount(inverse, weights=x, minlength=n)
    out = np.zeros((n,) + x.shape[1:])
    np.add.at(out, inverse, x)
    return out


def _scalar(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _pack(d: dict, vector: bool) -> dict:
    """Floats (None where undefined) for a scalar comparison, float arrays (NaN where undefined) per bin."""
    if vector:
        return d
    return {k: (_scalar(v) if isinstance(v, (np.ndarray, np.floating, float)) else v) for k, v in d.items()}


# ---------------------------------------------------------------- ratios, differences and means of sums

def _units(ref, cand, clusters, exposure):
    a, b = np.asarray(ref, float), np.asarray(cand, float)
    if a.shape != b.shape or a.ndim < 1:
        raise ValueError("ref and cand must be arrays of the same shape with units on axis 0")
    e = None if exposure is None else np.asarray(exposure, float)
    if e is not None and e.shape != a.shape[:1]:
        raise ValueError("exposure must be a 1-D array with one entry per row")
    if clusters is not None:
        g = np.asarray(clusters)
        if g.shape[:1] != a.shape[:1]:
            raise ValueError("clusters must have one label per row")
        _, inv = cluster_index(g)
        n = int(inv.max()) + 1 if inv.size else 0
        a, b = cluster_sums(a, inv, n), cluster_sums(b, inv, n)
        e = None if e is None else cluster_sums(e, inv, n)
    return a, b, e


def _sum_var(x, units):
    """batch_var of x over `units` units, of which only the first len(x) rows are listed (the rest are zero)."""
    m = x.shape[0]
    if units == m:
        return batch_var(x)
    mean = x.sum(axis=0) / units
    return units / (units - 1) * (((x - mean) ** 2).sum(axis=0) + (units - m) * mean ** 2)


def paired_ratio(ref, cand, clusters=None, exposure=None, units=None) -> dict:
    """cand/ref as a ratio of sums over paired units, and the difference of sums, with paired errors.

    ref, cand: per-row values (rows on axis 0; trailing axes are bins, compared bin by bin). clusters: optional unit
    label per row (rows of one unit are summed first: event- or shard-clustered errors); without it every row is a
    unit. exposure: optional per-row exposure (generated events, POT) common to both arms; the difference is then per
    exposure unit, (C - A)/E. units: total number of units when units with nothing in either arm are not listed
    (sparse event lists; >= the number of listed units, no exposure).

    ratio = C/A with the delta-method error sqrt(batch_var(c_u A - C a_u)) / A^2; difference = C - A with
    sqrt(batch_var(c_u - a_u)), or (C - A)/E with sqrt(batch_var((c_u - a_u) E - (C - A) e_u)) / E^2. The residuals
    are cross-multiplied, so integer counts in exact proportion (to each other or to the exposure) give exactly zero
    variance. Undefined values (A <= 0, E <= 0, fewer than two units) are None (scalar) or NaN (per bin); status is
    "ok" or "undefined_zero_reference" (scalar only; a NaN reference total also reports it). Nonfinite inputs
    propagate (NumPy convention); validate first where they must be refused.
    """
    a, b, e = _units(ref, cand, clusters, exposure)
    n = a.shape[0] if units is None else int(units)
    if units is not None and (e is not None or n < a.shape[0]):
        raise ValueError("units must be >= the listed units, and goes without exposure")
    A, B = a.sum(axis=0), b.sum(axis=0)
    vector = a.ndim > 1
    nan = np.full(np.shape(A), np.nan)
    good = A > 0
    ratio = np.divide(B, A, out=nan.copy(), where=good)
    if n > 1:
        ratio_se = np.divide(np.sqrt(_sum_var(b * A - B * a, n)), A * A, out=nan.copy(), where=good)
    else:
        ratio_se = nan.copy()
    if e is None:
        diff = B - A
        diff_se = np.sqrt(_sum_var(b - a, n)) if n > 1 else nan.copy()
    else:
        E = float(e.sum())
        diff = (B - A) / E if E > 0 else nan.copy()
        if n > 1 and E > 0:
            shape = (n,) + (1,) * (a.ndim - 1)
            diff_se = np.sqrt(batch_var((b - a) * E - (B - A) * e.reshape(shape))) / (E * E)
        else:
            diff_se = nan.copy()
    out = dict(units=int(n), ref=A, cand=B, ratio=ratio, ratio_se=ratio_se, difference=diff, difference_se=diff_se)
    out = _pack(out, vector)
    if not vector:
        out["status"] = "ok" if good else "undefined_zero_reference"
    return out


def paired_mean(ref, cand, clusters=None) -> dict:
    """Means of both arms over the same rows, their difference and ratio, with paired (cluster-robust) errors.

    The mean difference is the difference of sums per row: paired_ratio with unit exposure per row, so with clusters
    its error is sqrt(G/(G-1) sum_g (D_g - mean_d n_g)^2) / n (the ratio estimator of a clustered mean); without
    clusters it is the usual std(d, ddof=1)/sqrt(n). The ratio of means equals the ratio of sums.
    """
    a = np.asarray(ref, float)
    q = paired_ratio(ref, cand, clusters=clusters, exposure=np.ones(a.shape[0]))
    n = a.shape[0]
    mean = lambda x: (x / n if n else np.nan)
    ref_mean, cand_mean = mean(np.asarray(q["ref"], float)), mean(np.asarray(q["cand"], float))
    out = dict(rows=int(n), units=q["units"], ref=ref_mean, cand=cand_mean, difference=q["difference"],
               difference_se=q["difference_se"], ratio=q["ratio"], ratio_se=q["ratio_se"])
    return _pack(out, a.ndim > 1)


# ---------------------------------------------------------------- per-bin paired chi2 over shards

def paired_hist(ref, cand, min_count=0) -> dict:
    """Paired per-shard histogram comparison: ref, cand (shards, bins) on the same shards.

    d_sb = c_sb - a_sb, D_b = sum_s d_sb, var_b = batch_var(d)_b; chi2 = sum_b D_b^2 / var_b over bins with var_b > 0
    and at least min_count reference entries (min_count=0 keeps bins with no reference entries; the scorer's shard
    statistic drops them). With a variance estimated from S shards a correct arm has <chi2/ndf> = (S-1)/(S-3)
    (``expected_chi2_ndf``), not 1. chi2_ndf is 0.0 when no bin is usable (ndf = 0).
    """
    a, b = np.asarray(ref, float), np.asarray(cand, float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] < 2:
        raise ValueError("need matching (shards >= 2, bins) arrays")
    S = a.shape[0]
    d = b - a
    D = d.sum(0)
    var = batch_var(d)
    use = (var > 0) & (a.sum(0) >= min_count)
    ndf = int(use.sum())
    chi2 = float((D[use] ** 2 / var[use]).sum())
    return {"chi2": chi2, "ndf": ndf, "chi2_ndf": chi2 / ndf if ndf else 0.0,
            "expected_chi2_ndf": (S - 1) / (S - 3) if S > 3 else float("nan"), "difference": D, "variance": var,
            "used": use, "identical": bool(np.array_equal(a, b))}


def merge_tail(F, R, min_ref=25):
    """Merge bins from the top down until every merged bin's reference sum is at least min_ref (leftover low bins
    short of min_ref join the lowest complete group above them). Returns (F, R, groups: list of original bin indices per merged bin)."""
    tot = R.sum(0)
    groups, cur, acc = [], [], 0.0
    for b in range(len(tot) - 1, -1, -1):
        cur.insert(0, b)
        acc += tot[b]
        if acc >= min_ref:
            groups.insert(0, cur)
            cur, acc = [], 0.0
    if cur:
        if groups:
            groups[0] = cur + groups[0]
        else:
            groups = [cur]
    merge = lambda X: np.stack([X[:, g].sum(1) for g in groups], 1)
    return merge(F), merge(R), groups


def paired_shape(F, R, min_ref=25):
    """Per (tail-merged) bin: summed difference, its paired per-shard error and pull; chi2/ndf over bins with a
    nonzero error, with its null expectation (n - 1)/(n - 3) for t-distributed pulls of n shards.
    F, R: (shards, bins) of the candidate and the reference."""
    F, R = np.asarray(F, float), np.asarray(R, float)
    F, R, groups = merge_tail(F, R, min_ref)
    n = len(F)
    d = F - R
    D = d.sum(0)
    se = np.sqrt(n * d.var(0, ddof=1)) if n > 1 else np.zeros(D.shape)
    ok = se > 0
    pull = np.where(ok, D / np.where(ok, se, 1), 0.0)
    return {"fast": F.sum(0).tolist(), "ref": R.sum(0).tolist(), "diff_err": se.tolist(), "pull": pull.tolist(),
            "bins": groups, "zero_error_bins": [groups[i] for i in np.flatnonzero(~ok)],
            "chi2_ndf": float((pull[ok] ** 2).mean()) if ok.any() else np.nan, "ndf": int(ok.sum()),
            "chi2_ndf_null": (n - 1) / (n - 3) if n > 3 else np.nan,
            "max_abs_pull": float(np.abs(pull[ok]).max()) if ok.any() else np.nan}


# ---------------------------------------------------------------- jackknife

def jackknife_se(replicas, axis=0):
    """Jackknife standard error of leave-one-group-out replicas: sqrt((G-1)/G sum_g (r_g - mean r)^2) along axis."""
    r = np.asarray(replicas, float)
    g = r.shape[axis]
    return np.sqrt((g - 1) / g * ((r - r.mean(axis=axis, keepdims=True)) ** 2).sum(axis=axis))


def jackknife(fn, groups):
    """Delete-one-group jackknife standard error of fn(mask) over the distinct values of ``groups`` (the mask keeps
    every row but those of one group); nan with fewer than two groups."""
    groups = np.asarray(groups)
    g = np.unique(groups)
    if g.size < 2:
        return float("nan")
    return float(jackknife_se([fn(groups != k) for k in g]))


def jackknife_ratio(num, den, groups):
    """sum(num)/sum(den) and its delete-one-group jackknife error in closed form (no refits).

    Leave-one-out values (N - N_g)/(D - D_g); error sqrt((G-1)/G sum_g (r_g - mean r)^2). Returns (ratio, error):
    ratio None when sum(den) == 0, error None with fewer than two groups or a group holding the whole denominator.
    With den = ones it is the jackknife of a mean."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    unique, inverse = np.unique(groups, return_inverse=True)
    ns = np.bincount(inverse, weights=num)
    ds = np.bincount(inverse, weights=den)
    if den.sum() == 0:
        return None, None
    denominator = den.sum() - ds
    if len(unique) < 2 or np.any(denominator == 0):
        error = None
    else:
        error = float(jackknife_se((num.sum() - ns) / denominator))
    return float(num.sum() / den.sum()), error


# ---------------------------------------------------------------- bootstrap

def bootstrap(fn, n, n_boot=200, seed=0, skip=(RuntimeError, ValueError, TypeError)):
    """Paired row bootstrap: fn(idx) for n_boot resamples idx of range(n) drawn with replacement. Evaluate both arms
    on the same idx inside fn (paired). A replicate whose fn raises one of ``skip`` (a fit failing on an unlucky
    resample) is dropped. Returns the list of fn values in draw order (callers take std, quantiles, ...)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        try:
            out.append(fn(i))
        except skip:
            continue
    return out


# ---------------------------------------------------------------- paired-shard bootstrap of shapes

def _finite(a, context):
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite input or numeric overflow: {context}")


def _has_nonfinite(value):
    if isinstance(value, np.ndarray):
        return not bool(np.isfinite(value).all())
    if isinstance(value, dict):
        return any(_has_nonfinite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_nonfinite(item) for item in value)
    return isinstance(value, (float, np.floating)) and not np.isfinite(value)


def bootstrap_shapes(ref, cand, *, replicas=10000, seed=12345, batch_size=256, confidence=0.95):
    """Paired-shard multinomial bootstrap of (shards, bins) arrays: identical weights for both arms.

    Reports the total ratio cand/ref with a percentile interval, the total-variation shape distance
    TV = sum |q - p| / 2 of the unit-normalised shapes with its interval, the per-bin bootstrap RMS and bias of the
    fraction difference, and a centered-bootstrap null of TV (an approximate diagnostic, not an exact p-value).
    Replicas with an empty total are counted and dropped. Bounded matrix batches, no per-replica Python work beyond
    the batch loop. Arrays are returned as NumPy arrays (callers serialise).
    """
    if isinstance(replicas, (bool, np.bool_)) or not isinstance(replicas, (int, np.integer)) or replicas < 2:
        raise ValueError("replicas must be an integer >= 2")
    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    a, b = np.asarray(ref, dtype=float), np.asarray(cand, dtype=float)
    if a.ndim != 2 or a.shape != b.shape or a.shape[0] < 2 or a.shape[1] < 1:
        raise ValueError("need matching (>=2 shards, >=1 bins) arrays")
    _finite(a, "reference values")
    _finite(b, "candidate values")
    if (a < 0).any() or (b < 0).any():
        raise ValueError("negative bin values are not probability shapes")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            result = _bootstrap(a, b, replicas, seed, batch_size, confidence)
        except FloatingPointError as exc:
            raise ValueError("numeric overflow in bootstrap") from exc
    if _has_nonfinite(result):
        raise ValueError("nonfinite arithmetic in bootstrap summaries")
    return result


def _bootstrap(a, b, replicas, seed, batch_size, confidence):
    n, bins = a.shape
    total_a, total_b = a.sum(axis=0), b.sum(axis=0)
    sa, sb = float(total_a.sum()), float(total_b.sum())
    _finite(np.array([sa, sb]), "aggregate totals")
    observed_ratio = sb / sa if sa > 0 else None
    delta = total_b / sb - total_a / sa if sa > 0 and sb > 0 else None
    observed_tv = float(np.abs(delta).sum() / 2) if delta is not None else None
    ratios, tvs, null_tvs = np.empty(replicas), np.empty(replicas), np.empty(replicas)
    nr = ns = zero_a = zero_b = zero_both = 0
    squares, shifts = np.zeros(bins), np.zeros(bins)
    rng = np.random.default_rng(seed)
    for start in range(0, replicas, batch_size):
        size = min(batch_size, replicas - start)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        ar, br = weights @ a, weights @ b
        ta, tb = ar.sum(axis=1), br.sum(axis=1)
        _finite(ta, "bootstrap reference totals")
        _finite(tb, "bootstrap candidate totals")
        za, zb = ta == 0, tb == 0
        zero_a += int(za.sum())
        zero_b += int(zb.sum())
        zero_both += int((za & zb).sum())
        valid_r, valid_s = ~za, ~(za | zb)
        cr, cs = int(valid_r.sum()), int(valid_s.sum())
        ratios[nr:nr + cr] = tb[valid_r] / ta[valid_r]
        nr += cr
        if delta is not None and cs:
            dstar = br[valid_s] / tb[valid_s, None] - ar[valid_s] / ta[valid_s, None]
            centered = dstar - delta
            tvs[ns:ns + cs] = np.abs(dstar).sum(axis=1) / 2
            null_tvs[ns:ns + cs] = np.abs(centered).sum(axis=1) / 2
            squares += np.square(centered).sum(axis=0)
            shifts += centered.sum(axis=0)
            ns += cs
    alpha = (1 - confidence) / 2

    def interval(values):
        return np.quantile(values, [alpha, 1 - alpha]).tolist() if len(values) else None

    def status(valid, observed):
        if observed is None:
            return "undefined_observed_zero_total"
        if valid == 0:
            return "undefined_all_replicas"
        return "conditional_on_defined_replicas" if valid < replicas else "estimated"

    ratio = dict(status=status(nr, observed_ratio), value=observed_ratio,
                 relative_difference=observed_ratio - 1 if observed_ratio is not None else None,
                 percentile_ci=interval(ratios[:nr]), valid_replicas=nr,
                 undefined_zero_reference_replicas=zero_a)
    shape = dict(status=status(ns, observed_tv), total_variation=observed_tv,
                 percentile_tv_ci=interval(tvs[:ns]), valid_replicas=ns,
                 undefined_zero_either_total_replicas=zero_a + zero_b - zero_both,
                 ref_fraction=total_a / sa if sa else None,
                 cand_fraction=total_b / sb if sb else None,
                 fraction_difference=delta,
                 fraction_difference_bootstrap_rms=np.sqrt(squares / ns) if ns else None,
                 fraction_difference_bootstrap_bias=shifts / ns if ns else None,
                 centered_tv_null=None)
    if ns:
        exceedances = int(np.count_nonzero(null_tvs[:ns] >= observed_tv))
        tail = (exceedances + 1) / (ns + 1)
        shape["centered_tv_null"] = dict(
            status="conditional_on_defined_replicas" if ns < replicas else "approximate_diagnostic",
            definition="T0*=0.5*sum(abs((q*-p*)-(q-p))); compare to observed TV",
            quantile_probabilities=[0.5, 0.9, 0.95, 0.99],
            quantiles=np.quantile(null_tvs[:ns], [0.5, 0.9, 0.95, 0.99]),
            mean=float(null_tvs[:ns].mean()), rms=float(np.sqrt(np.square(null_tvs[:ns]).mean())),
            exceedances=exceedances, valid_replicas=ns,
            tail_probability_plus_one=tail,
            monte_carlo_se_approx=float(np.sqrt(tail * (1 - tail) / ns)),
            minimum_tail_resolution=1 / (ns + 1),
            interpretation="Unadjusted centered-bootstrap diagnostic, not exact p-value; no acceptance threshold.")
    return dict(shards=n, bins=bins, total_ref=sa, total_cand=sb,
                total_difference=sb - sa, rate_ratio=ratio, shape=shape,
                zero_total_replicas=dict(ref=zero_a, cand=zero_b, both=zero_both),
                shard_totals_ref=a.sum(axis=1), shard_totals_cand=b.sum(axis=1))


# ---------------------------------------------------------------- ECDF quantile shift

def cdf_shift(tf, ts, cf=None, cs=None, levels=(0.1, 0.5, 0.9), window=1.0):
    """Horizontal distance between the candidate (tf) and reference (ts) ECDFs at the reference's quantiles,
    shift = -(F_cand(t_q) - F_ref(t_q)) / f(t_q), f = reference density over t_q +- window, and its standard error.

    cf, cs: cluster ids (e.g. event keys) of each entry. The error is cluster-robust (entries of one cluster are not
    independent) and paired by cluster across the arms: var(F_cand - F_ref) = sum_c d_c^2 with
    d_c = (k_f,c - F_f n_f,c) / N_f - (k_s,c - F_s n_s,c) / N_s, where k counts the cluster's entries below t_q.
    Without cluster ids each entry is its own cluster (binomial). Returns (shift [L], error [L])."""
    tf, ts = np.asarray(tf, float), np.asarray(ts, float)
    srt_f, srt_s = np.sort(tf), np.sort(ts)
    qs = np.quantile(srt_s, levels)

    def cdf(a, x):
        return np.searchsorted(a, x, side="right") / len(a)
    dens = np.maximum((cdf(srt_s, qs + window) - cdf(srt_s, qs - window)) / (2.0 * window), 1e-12)
    Ff, Fs = cdf(srt_f, qs), cdf(srt_s, qs)
    shift = -(Ff - Fs) / dens
    if (cf is None) != (cs is None):
        raise ValueError("give cluster ids for both arms or for neither (defaults would collide with real ids)")
    cf = np.arange(len(tf)) if cf is None else np.asarray(cf)
    cs = (np.arange(len(ts)) + len(tf)) if cs is None else np.asarray(cs)
    keys, inv = np.unique(np.concatenate([cf, cs]), return_inverse=True)
    i_f, i_s = inv[:len(tf)], inv[len(tf):]
    nf_c = np.bincount(i_f, minlength=len(keys)).astype(float)
    ns_c = np.bincount(i_s, minlength=len(keys)).astype(float)
    err = np.empty(len(qs))
    for j, q in enumerate(qs):                      # a few levels: a short loop, vectorised over clusters
        kf_c = np.bincount(i_f, weights=(tf <= q).astype(float), minlength=len(keys))
        ks_c = np.bincount(i_s, weights=(ts <= q).astype(float), minlength=len(keys))
        d = (kf_c - Ff[j] * nf_c) / len(tf) - (ks_c - Fs[j] * ns_c) / len(ts)
        err[j] = np.sqrt(np.sum(d * d)) / dens[j]
    return shift, err


# ---------------------------------------------------------------- event-clustered histograms

def _cell_keys(clusters, idx, nbins):
    """cluster * nbins + bin as int64, refusing ids that would wrap: non-integral, or |id| >= 2**63 / nbins."""
    c = np.asarray(clusters)
    if c.size:
        if c.dtype.kind == "f" and not np.all(np.isfinite(c) & (c == np.floor(c))):
            raise ValueError("cluster ids must be integers")
        if c.dtype.kind not in "iuf" or max(abs(int(c.min())), abs(int(c.max()))) >= np.iinfo(np.int64).max // max(nbins, 1):
            raise ValueError("cluster ids must be integers with |id| < 2**63 / nbins (use dense indices, e.g. the "
                             "inverse of np.unique(..., return_inverse=True))")
    return c.astype(np.int64) * nbins + idx


def clustered_counts(clusters, idx, nbins, weights=None):
    """Entries per bin and the exact clustered second moment sum_c n_cb^2, from the cluster (event) id and the bin
    index of each entry (0 <= idx < nbins). Returns (n [nbins], sumw2 [nbins]); var(n_b) is estimated by sumw2_b.
    With ``weights``, n_b is the sum of the weights and n_cb the summed weight of cluster c in bin b (e.g. copies of
    one source event that carry rate weights). Cluster ids are integers with |id| < 2**63 / nbins (dense indices;
    large hashed keys would wrap and raise)."""
    idx = np.asarray(idx)
    if idx.size and (idx.min() < 0 or idx.max() >= nbins):
        raise ValueError("bin indices must lie in [0, nbins)")
    if weights is None:
        n = np.bincount(idx, minlength=nbins).astype(float)
    else:
        weights = np.asarray(weights, float)
        if weights.shape != idx.shape:
            raise ValueError("weights must have one entry per bin index")
        n = np.bincount(idx, weights=weights, minlength=nbins)
    if not len(idx):
        return n, np.zeros(nbins)
    u, c = _cell_sums(_cell_keys(clusters, idx, nbins), weights)
    return n, np.bincount(u % nbins, weights=c ** 2, minlength=nbins)


def _cell_sums(keys, weights):
    """Sorted unique cell keys and the count (float) or summed weight of each."""
    if weights is None:
        u, c = np.unique(keys, return_counts=True)
        return u, c.astype(float)
    u, inv = np.unique(keys, return_inverse=True)
    return u, np.bincount(inv.reshape(-1), weights=weights, minlength=len(u))


def clustered_hist(x, clusters, edges, weights=None):
    """Histogram of x with its per-(cluster, bin) counts: (N_b, sum_c n_cb^2, keys c * nbin + b, n_cb).

    Bins follow numpy.histogram (last bin closed); entries outside the edges or not finite are dropped. Cluster ids
    as in :func:`clustered_counts`. With ``weights``, N_b and n_cb are summed weights (n_cb float). The keys and
    per-cell counts feed :func:`paired_sumsq`."""
    x = np.asarray(x, float)
    nb = len(edges) - 1
    b = np.searchsorted(edges, x, side="right") - 1
    b = np.where(x == edges[-1], nb - 1, b)
    m = (b >= 0) & (b < nb) & np.isfinite(x)
    if weights is None:
        k, n = np.unique(_cell_keys(np.asarray(clusters)[m], b[m], nb), return_counts=True)
        N = np.bincount(k % nb, weights=n, minlength=nb)
    else:
        w = np.asarray(weights, float)
        if w.shape != x.shape:
            raise ValueError("weights must have one entry per value")
        k, n = _cell_sums(_cell_keys(np.asarray(clusters)[m], b[m], nb), w[m])
        N = np.bincount(b[m], weights=w[m], minlength=nb)
    V = np.bincount(k % nb, weights=n.astype(float) ** 2, minlength=nb)
    return N, V, k, n


def paired_sumsq(h1, h2, nb):
    """sum over clusters of (n1_cb - n2_cb)^2 per bin, from two :func:`clustered_hist` results on the same clusters
    (the paired variance of the bin difference)."""
    k = np.concatenate([h1[2], h2[2]])
    w = np.concatenate([h1[3], -h2[3]]).astype(float)
    u, inv = np.unique(k, return_inverse=True)
    d = np.bincount(inv, weights=w)
    return np.bincount(u % nb, weights=d * d, minlength=nb)


# ---------------------------------------------------------------- small helpers

def shard_hist(shard, values, edges, n_shards):
    """Per-shard histograms (n_shards, bins) of values with shard index 0..n_shards-1 per entry (numpy.histogram
    binning; the rows are a hists.json "shards" entry, see hepsimbench.score)."""
    return np.histogram2d(shard, values, bins=[np.arange(n_shards + 1) - 0.5, edges])[0]


def chi2ndf(n1, n2, var=None):
    """sum (n1 - n2)^2 / var over the bins with var > 0, divided by their number (var default n1 + n2).
    Returns (chi2/ndf, ndf)."""
    n1, n2 = np.asarray(n1, float), np.asarray(n2, float)
    v = n1 + n2 if var is None else np.asarray(var, float)
    nz = v > 0
    return float(((n1[nz] - n2[nz]) ** 2 / v[nz]).sum() / max(nz.sum(), 1)), int(nz.sum())


def binomial_ratio(k1, n1, k2, n2):
    """Two independent binomial fractions a = k1/n1 (reference), b = k2/n2 (candidate) and b/a with the
    propagated error (independent samples, not paired). Needs n1, n2 > 0 and k1 > 0 (Python ints raise
    ZeroDivisionError otherwise, NumPy scalars give inf/nan)."""
    a, b = k1 / n1, k2 / n2
    ea, eb = np.sqrt(a * (1 - a) / n1), np.sqrt(b * (1 - b) / n2)
    return dict(ref=a, ref_err=ea, cand=b, cand_err=eb, ratio=b / a, ratio_err=b / a * np.hypot(ea / a, eb / b))
