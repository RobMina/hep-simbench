"""Robust statistics shared by every comparison, so the numbers are consistent across analyses.

Sample input: :func:`resid_stats`, :func:`mean_se`, :func:`mpv`, :func:`mpv_fit`, :func:`ratio_band`. Histogram input (fixed-edge
histograms accumulated over shards, e.g. ROOT validation files): :func:`mpv_fit_hist`, :func:`hist_median`,
:func:`ratio_band_hist` (the reference's quantile range in equal-index groups), :func:`ratio_band_content` (groups
of equal reference content). Unpaired shape tests of two count histograms: :func:`chi2_uu` (ROOT Chi2Test "UU"),
:func:`tri_disc` (bias-corrected triangular discrimination, a size-free shape distance),
:func:`chi2_normalized` (unit-area shapes), :func:`hist_summary` (chi2/ndf, binned KS distance, total and mean
shifts, largest pull), :func:`chi2_errors` (binned rates with their own errors). Fractions: :func:`jeffreys`,
:func:`fraction`. Residuals of paired values: :func:`residual_summary`. Ranks: :func:`ranks`, :func:`spearman`.
Thresholds: :func:`compound_factor` (clustered-count variance factor), :func:`floor_threshold` (flag against a seed
floor).
"""
import warnings

import numpy as np

from .paired import chi2ndf


def resid_stats(arr):
    """n, mean, std, median and robust core sigma (p84-p16)/2 of an array; NaNs dropped."""
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "coresig": float("nan")}
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=0)), "median": float(np.median(a)),
            "coresig": float((np.percentile(a, 84) - np.percentile(a, 16)) / 2.0)}


def mpv(x, lo=0.0, hi=15.0, nbins=150, half_window=3):
    """Most probable value: count-weighted mean of the bin centres within +-half_window bins of the histogram peak."""
    h, e = np.histogram(np.asarray(x, dtype=float), bins=nbins, range=(lo, hi))
    k = int(np.argmax(h))
    sl = slice(max(k - half_window, 0), min(k + half_window + 1, nbins))
    c = 0.5 * (e[:-1] + e[1:])
    w = h[sl].astype(float)
    return float((c[sl] * w).sum() / w.sum()) if w.sum() else float("nan")


def mpv_fit(x, lo=0.0, hi=15.0, nbins=200, lo_q=0.10, hi_q=0.60):
    """Most probable value and its statistical error from a Moyal (Landau approximation) fit to the histogram core.

    Fit range: the lo_q to hi_q quantiles of the sample inside [lo, hi] (rising edge, peak, start of the falling edge;
    not the long tail). Weighted least squares on counts with Poisson errors. Returns (mpv, err); nan if the fit fails.
    Unlike mpv (argmax), it uses the whole core, so a flat-topped peak does not make it jump between bins.
    """
    from scipy.optimize import curve_fit
    h, e = np.histogram(np.asarray(x, dtype=float), bins=nbins, range=(lo, hi))
    h = h.astype(float)
    c = 0.5 * (e[:-1] + e[1:])
    if h.sum() < 100:
        return float("nan"), float("nan")
    cdf = np.cumsum(h) / h.sum()
    sel = (cdf >= lo_q) & (cdf <= hi_q) & (h > 0)
    if sel.sum() < 4:
        return float("nan"), float("nan")

    def moyal(t, a, mu, sig):
        z = (t - mu) / sig
        return a * np.exp(-0.5 * (z + np.exp(-z)))

    k = int(np.argmax(np.where(sel, h, 0)))
    p0 = (h[k] / np.exp(-0.5), c[k], max(0.3 * c[k], (hi - lo) / nbins))
    try:
        par, cov = curve_fit(moyal, c[sel], h[sel], p0=p0, sigma=np.sqrt(h[sel]), absolute_sigma=True, maxfev=10000)
        return float(par[1]), float(np.sqrt(cov[1, 1]))
    except (RuntimeError, ValueError):
        return float("nan"), float("nan")


def ratio_band(fast, ref, q=(0.05, 0.95), nbins=20, min_ref=400):
    """Binned fast/ref of unit-normalised histograms over the reference's q-range.

    Returns the max |ratio - 1| over bins with >= min_ref reference entries, also with a 2-sigma statistical allowance
    subtracted (the quantity compared with the V1/V2 binned-ratio thresholds), and the edges and counts used.
    """
    fast = np.asarray(fast, dtype=float)
    ref = np.asarray(ref, dtype=float)
    lo, hi = np.quantile(ref, q)
    hf, edges = np.histogram(fast, bins=nbins, range=(lo, hi))
    hr, _ = np.histogram(ref, bins=nbins, range=(lo, hi))
    ok = hr >= min_ref
    if not ok.any():
        return {"max_abs_dev": None, "max_abs_dev_minus_2sigma": None, "nbins_used": 0,
                "edges": edges, "h_fast": hf, "h_ref": hr}
    r = (hf[ok] / len(fast)) / (hr[ok] / len(ref))
    err = r * np.sqrt(1 / np.maximum(hf[ok], 1) + 1 / hr[ok])
    return {"max_abs_dev": float(np.abs(r - 1).max()),
            "max_abs_dev_minus_2sigma": float(np.maximum(np.abs(r - 1) - 2 * err, 0).max()),
            "nbins_used": int(ok.sum()), "edges": edges, "h_fast": hf, "h_ref": hr}


def mean_se(x):
    """(mean, standard error of the mean std(ddof=1)/sqrt(n)); nan where undefined (no entries, one entry)."""
    x = np.asarray(x, float)
    n = len(x)
    return (float(x.mean()) if n else float("nan"),
            float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"))


def chi2_normalized(ha, hb):
    """Shape chi2 of two count histograms normalised to unit area: sum (ha/A - hb/B)^2 / (ha/A^2 + hb/B^2) over
    bins with a positive variance. Returns (chi2, ndf); (nan, 0) when either histogram is empty."""
    ha, hb = np.asarray(ha), np.asarray(hb)
    na, nb = ha.sum(), hb.sum()
    if not na or not nb:
        return float("nan"), 0
    var = ha / na ** 2 + hb / nb ** 2
    ok = var > 0
    return float(((ha / na - hb / nb)[ok] ** 2 / var[ok]).sum()), int(ok.sum())


# ---------------------------------------------------------------- fractions

def jeffreys(k: int, n: int, cl: float = 0.6827):
    """Central Jeffreys interval for k successes in n: Beta(k + 1/2, n - k + 1/2) quantiles (0/1 at the edges)."""
    from scipy.stats import beta
    if n <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    a = (1 - cl) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k + 0.5, n - k + 0.5))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 0.5, n - k + 0.5))
    return lo, hi


def fraction(flags, weights=None, cl: float = 0.6827) -> dict:
    """k/n of a boolean array, with its Jeffreys interval (unweighted counts) and the weighted fraction if given."""
    f = np.asarray(flags, bool)
    k, n = int(f.sum()), int(f.size)
    lo, hi = jeffreys(k, n, cl)
    out = {"k": k, "n": n, "frac": k / n if n else float("nan"), "lo": lo, "hi": hi, "cl": cl}
    if weights is not None:
        w = np.asarray(weights, float)
        out["frac_weighted"] = float((w * f).sum() / w.sum()) if w.sum() > 0 else float("nan")
    return out


# ---------------------------------------------------------------- histogram input

def valid_hist(h):
    """A usable count histogram: finite, nonnegative entries with a finite positive total."""
    return bool(np.all(np.isfinite(h)) and np.all(h >= 0) and np.isfinite(h.sum()) and h.sum() > 0)


def mpv_fit_hist(h, edges, lo_q=0.15, hi_q=0.70, scale0=0.15, maxfev=5000, min_entries=100):
    """Moyal (Landau approximation) fit to the core of a fixed-edge histogram, with checks; a dict, never a raise.

    Fit range: bins with the cumulative fraction in [lo_q, hi_q] (and content > 0), at least 4. Start: the peak bin
    of the range, width scale0 x its centre. A fit is valid when it converges without an OptimizeWarning, has a
    positive amplitude, width and MPV inside the fitted range, a positive-definite covariance, and a width, MPV error
    and width error no larger than the range (else the core is not identified). Returns {"valid", "reason", "mpv",
    "error", "scale_error", "nbins_fit", "range", "parameters"}; reason is None when valid. Every return holds
    "valid", "reason", "mpv", "error" and "nbins_fit"; "range" is added once the fit range is known, "parameters"
    once a fit converged, "scale_error" with a usable covariance (read the optional keys with .get).
    """
    from scipy.optimize import OptimizeWarning, curve_fit
    h = np.asarray(h, float)
    edges = np.asarray(edges, float)
    c = 0.5 * (edges[:-1] + edges[1:])
    result = {"valid": False, "reason": None, "mpv": None, "error": None, "nbins_fit": 0}
    if not valid_hist(h) or h.sum() < min_entries:
        return dict(result, reason="invalid_or_insufficient_histogram")
    cdf = np.cumsum(h) / h.sum()
    sel = (cdf >= lo_q) & (cdf <= hi_q) & (h > 0)
    result["nbins_fit"] = int(sel.sum())
    if sel.sum() < 4:
        return dict(result, reason="insufficient_fit_bins")
    lo, hi = float(c[sel][0]), float(c[sel][-1])
    width = hi - lo
    result["range"] = [lo, hi]

    def moyal(x, a, mu, sig):
        z = (x - mu) / sig
        return a * np.exp(-0.5 * (z + np.exp(-z)))

    k = int(np.argmax(np.where(sel, h, 0)))
    p0 = (h[k] / np.exp(-0.5), c[k], scale0 * c[k])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                par, cov = curve_fit(moyal, c[sel], h[sel], p0=p0, sigma=np.sqrt(h[sel]),
                                     absolute_sigma=True, maxfev=maxfev)
    except (RuntimeError, ValueError, TypeError, OptimizeWarning):
        return dict(result, reason="fit_failed")
    result["parameters"] = np.asarray(par).tolist()
    if not np.all(np.isfinite(par)) or par[0] <= 0 or par[2] <= 0 or par[1] <= 0 or not lo <= par[1] <= hi:
        return dict(result, reason="unphysical_or_out_of_core_fit")
    if not np.all(np.isfinite(cov)) or not np.allclose(cov, cov.T) or np.any(np.linalg.eigvalsh(cov) <= 0):
        return dict(result, reason="invalid_covariance")
    error = float(np.sqrt(cov[1, 1]))
    scale_error = float(np.sqrt(cov[2, 2]))
    result.update(mpv=float(par[1]), error=error, scale_error=scale_error)
    if par[2] > width or error > width or scale_error > width:
        return dict(result, reason="unidentified_core_fit")
    return dict(result, valid=True)


def hist_median(h, edges, min_entries=50):
    """Median by linear interpolation in the cumulative histogram, and its large-sample error 1/(2 f(m) sqrt(N))
    with the density f averaged over +-5 bins around the median; (nan, nan) below min_entries."""
    h = np.asarray(h, float)
    n = h.sum()
    if n < min_entries:
        return float("nan"), float("nan")
    cdf = np.r_[0.0, np.cumsum(h)] / n
    m = float(np.interp(0.5, cdf, edges))
    k = min(int(np.searchsorted(edges, m, "right")) - 1, len(h) - 1)
    lo, hi = max(k - 5, 0), min(k + 6, len(h))
    dens = h[lo:hi].sum() / n / (edges[hi] - edges[lo])
    return m, float(1.0 / (2.0 * dens * np.sqrt(n))) if dens > 0 else float("nan")


def ratio_band_hist(hf, hr, edges, q=(0.05, 0.95), nbins=20, min_ref=400):
    """ratio_band on fixed-edge histograms: fast/ref of unit-normalised histograms over the reference's q-range,
    the range's bins split into nbins groups of equal bin count; groups with >= min_ref reference entries are used.

    Returns {"valid", "reason", "max_abs_dev", "max_abs_dev_minus_2sigma", "chi2_ndf", "nbins_used"}, plus "range"
    once the histograms are usable; an empty candidate group in a used group is invalid (no ratio)."""
    hf, hr = np.asarray(hf, float), np.asarray(hr, float)
    result = {"max_abs_dev": None, "max_abs_dev_minus_2sigma": None, "chi2_ndf": None,
              "nbins_used": 0, "valid": False, "reason": None}
    if not valid_hist(hf) or not valid_hist(hr):
        return dict(result, reason="invalid_or_empty_histogram")
    cdf = np.cumsum(hr) / hr.sum()
    lo_i, hi_i = int(np.searchsorted(cdf, q[0])), int(np.searchsorted(cdf, q[1])) + 1
    groups = np.array_split(np.arange(lo_i, min(hi_i, len(hr))), nbins)
    rf = np.array([hf[g].sum() for g in groups if len(g)])
    rr = np.array([hr[g].sum() for g in groups if len(g)])
    ok = rr >= min_ref
    result.update(nbins_used=int(ok.sum()), range=[float(edges[lo_i]), float(edges[min(hi_i, len(hr))])])
    if not ok.any():
        return dict(result, reason="no_populated_comparison_bins")
    if np.any(rf[ok] == 0):
        return dict(result, reason="empty_candidate_comparison_bin")
    r = (rf[ok] / hf.sum()) / (rr[ok] / hr.sum())
    err = r * np.sqrt(1 / rf[ok] + 1 / rr[ok])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        chi2 = float(np.sum(((r - 1) / err) ** 2) / ok.sum())
    if not np.isfinite(chi2):
        return dict(result, reason="nonfinite_ratio_statistic")
    return dict(result, valid=True, chi2_ndf=chi2, max_abs_dev=float(np.abs(r - 1).max()),
                max_abs_dev_minus_2sigma=float(np.maximum(np.abs(r - 1) - 2 * err, 0).max()))


def ratio_band_content(hf, hr, edges, lo, hi, nbins=20, min_ref=100):
    """fast/ref of unit-normalised fixed-edge spectra in nbins groups of equal reference content over [lo, hi).

    Returns {"max_abs_dev", "max_abs_dev_minus_2sigma", "chi2_ndf", "nbins_used"} (None values when the reference
    holds fewer than nbins x min_ref entries or no group reaches min_ref)."""
    hf, hr = np.asarray(hf, float), np.asarray(hr, float)
    i0, i1 = int(np.searchsorted(edges, lo)), int(np.searchsorted(edges, hi))
    hf, hr = hf[i0:i1], hr[i0:i1]
    if hr.sum() < nbins * min_ref:
        return {"max_abs_dev": None, "max_abs_dev_minus_2sigma": None, "chi2_ndf": None, "nbins_used": 0}
    cdf = np.cumsum(hr) / hr.sum()
    cut = np.searchsorted(cdf, np.arange(1, nbins) / nbins, side="right")   # a bin that completes a quantile stays below
    rf = np.array([a.sum() for a in np.split(hf, cut)])
    rr = np.array([a.sum() for a in np.split(hr, cut)])
    ok = rr >= min_ref
    if not ok.any():
        return {"max_abs_dev": None, "max_abs_dev_minus_2sigma": None, "chi2_ndf": None, "nbins_used": 0}
    r = (rf[ok] / max(hf.sum(), 1)) / (rr[ok] / hr.sum())
    err = r * np.sqrt(1 / np.maximum(rf[ok], 1) + 1 / rr[ok])
    return {"max_abs_dev": float(np.abs(r - 1).max()),
            "max_abs_dev_minus_2sigma": float(np.maximum(np.abs(r - 1) - 2 * err, 0).max()),
            "chi2_ndf": float(np.sum(np.divide((r - 1) ** 2, err ** 2, out=np.full_like(r, np.inf), where=err > 0))
                              / ok.sum()), "nbins_used": int(ok.sum())}


# ---------------------------------------------------------------- unpaired shape tests of two count histograms

def chi2_uu(a, b):
    """Two-sample homogeneity chi2 of unweighted histograms (ROOT Chi2Test "UU"): sum over bins filled in either of
    (sqrt(B/A) a - sqrt(A/B) b)^2 / (a + b); a bin empty in one sample is bounded by the other's statistics, so a
    large reference does not inflate it. Returns (chi2, ndf), (0.0, 0) when either histogram is empty."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    A, B = a.sum(), b.sum()
    if A <= 0 or B <= 0:
        return 0.0, 0
    m = (a + b) > 0
    num = (np.sqrt(B / A) * a[m] - np.sqrt(A / B) * b[m]) ** 2
    return float((num / (a[m] + b[m])).sum()), int(m.sum() - 1)


def tri_disc(a, b):
    """Bias-corrected triangular discrimination of count arrays a [..., n] and b [n]: sum over bins of
    ((p - q)^2 - p (1 - p)/(A - 1) - q (1 - q)/(B - 1)) / (p + q), p = a/A, q = b/B. The numerator is unbiased for
    the squared shape difference under multinomial sampling, so the value is near zero for the same parent shape
    whatever the sample sizes (the denominator's own noise leaves a small residual). One value per leading index
    of a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    A, B = a.sum(-1, keepdims=True), b.sum()
    pa, qb = a / A, b / B
    den = pa + qb
    # unbiased multinomial variances of the unit-normalised shapes: p (1 - p) / A estimated by p^ (1 - p^) / (A - 1)
    num = (pa - qb) ** 2 - pa * (1 - pa) / np.maximum(A - 1, 1) - qb * (1 - qb) / max(B - 1, 1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0).sum(-1)


# ---------------------------------------------------------------- binned comparisons and small summaries

def hist_summary(n1, n2, centres) -> dict:
    """Summary of two count histograms on the same bins (n1 reference, n2 candidate), unpaired.

    Status ``both_empty`` / ``one_empty`` (then only the totals and the number of bins with entries), else ``ok`` with:
    chi2/ndf with variance n1 + n2 over the bins with entries (:func:`hepsimbench.paired.chi2ndf`), the largest
    distance between the two binned CDFs (``ks``), the relative total difference, the mean shift (bin centres)
    divided by the span of the centres, and the largest |pull| (n1 - n2) / sqrt(n1 + n2)."""
    n1, n2, centres = np.asarray(n1, float), np.asarray(n2, float), np.asarray(centres, float)
    m = (n1 + n2) > 0
    t1, t2 = n1.sum(), n2.sum()
    out = {"n_ref": float(t1), "n_cand": float(t2), "bins": int(m.sum())}
    if t1 == 0 and t2 == 0:
        return {**out, "status": "both_empty"}
    if t1 == 0 or t2 == 0:
        return {**out, "status": "one_empty"}
    pull = (n1[m] - n2[m]) / np.sqrt((n1 + n2)[m])
    c1, c2 = np.cumsum(n1) / t1, np.cumsum(n2) / t2
    mu1, mu2 = (centres * n1).sum() / t1, (centres * n2).sum() / t2
    w = centres.max() - centres.min() or 1.0
    return {**out, "status": "ok", "chi2ndf": chi2ndf(n1, n2)[0], "ks": float(np.abs(c1 - c2).max()),
            "total_rel": float((t2 - t1) / t1), "mean_shift_rel_width": float((mu2 - mu1) / w),
            "max_abs_pull": float(np.abs(pull).max())}


def chi2_errors(a, ea, b, eb, shape=False):
    """chi2 of two binned rates with their own errors, sum (a - b)^2 / (ea^2 + eb^2) over the bins with a positive
    variance. ``shape``: each normalised to unit sum first (errors scaled alike; the normalisation's correlation is
    ignored) and one degree of freedom less. Returns (chi2, ndf); (nan, 0) for a shape test of an empty histogram."""
    a, ea, b, eb = (np.asarray(v, float) for v in (a, ea, b, eb))
    if shape:
        sa, sb = a.sum(), b.sum()
        if sa <= 0 or sb <= 0:
            return float("nan"), 0
        a, ea, b, eb = a / sa, ea / sa, b / sb, eb / sb
    var = ea ** 2 + eb ** 2
    use = var > 0
    return float(((a - b)[use] ** 2 / var[use]).sum()), max(int(use.sum()) - (1 if shape else 0), 0)


def residual_summary(a, b, rel=False, q=(1, 16, 50, 84, 99), tol=None) -> dict:
    """Residuals d = a - b (``rel``: (a - b) / b, with b = 0 entries divided by 1): n, mean, rms (std, ddof 0), the
    percentiles ``q`` and, with ``tol``, the fraction with |d| < tol. No NaN filtering; nan for an empty sample.
    The inputs keep their dtype (a float32 pair is summarised in float32, as its own arithmetic would be); pass
    floats, since unsigned integers would wrap in a - b. For a one-sample summary that drops NaNs and gives the core
    width see :func:`resid_stats`."""
    a, b = np.asarray(a), np.asarray(b)
    d = (a - b) / np.where(b != 0, b, 1) if rel else a - b
    empty = not d.size
    out = {"n": int(d.size), "mean": float("nan") if empty else float(np.mean(d)),
           "rms": float("nan") if empty else float(np.std(d)),
           "quantiles": [float("nan")] * len(q) if empty else [float(v) for v in np.percentile(d, list(q))]}
    if tol is not None:
        out["frac_within"] = float("nan") if empty else float(np.mean(np.abs(d) < tol))
    return out


def ranks(x):
    """Ranks 0..n-1 of finite x in ascending order, ties given their average rank."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(a, b):
    """Spearman rank correlation (average ranks for ties); nan when either sample is empty, holds a NaN or has a
    single distinct value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or np.isnan(a).any() or np.isnan(b).any():
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def compound_factor(counts, values):
    """Variance factor of a compound-Poisson count, <m^2>/<m> = sum c m^2 / sum c m, from a multiplicity histogram
    (``counts`` of each multiplicity ``values`` m; select m > 0 first). var(N) = factor * N when the N entries come
    in clusters of m. Returns 0 for an empty histogram."""
    c, m = np.asarray(counts, float), np.asarray(values, float)
    return float((c * m ** 2).sum() / max((c * m).sum(), 1e-300))


def floor_threshold(floor, minimum=2.0, scale=3.0):
    """Flag threshold of a statistic against its seed floor (the same statistic for two arms that differ only by
    their random seed): max(minimum, scale x floor), or ``minimum`` without a floor."""
    return max(minimum, scale * floor) if floor is not None else minimum
