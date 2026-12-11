"""Sign-flip nulls and family-wise limits for paired per-shard comparisons of many histograms.

Two arms on the same S shards: d_sb = n_cand,sb - n_ref,sb, D_b = sum_s d_sb, var_b = batch_var(d)_b. Then
- :func:`t2_mean`: chi2/ndf = mean_b D_b^2 / var_b from the sums D and S2 = sum_s d_sb^2 (cheap under resampling);
- :func:`bias_factor`: (S-3)/(S-1), which makes the null mean of that chi2/ndf 1 (D/sigma is a Student t with S-1 dof);
- :func:`flips`: random sign vectors shared by every histogram of a comparison, so correlations within and between
  histograms survive in the null (bins of one histogram are correlated and chi2(ndf) is the wrong reference);
- :func:`gamma_fit`, :func:`family_limits`: one limit per histogram at family-wise rate alpha: gamma tails fitted to
  each histogram's flip distribution equalise the histograms and the alpha quantile of the per-flip minimum p sets
  the common p, so the rate holds whatever the true tails are.

NumPy, plus SciPy's incomplete gamma functions inside :func:`family_limits` (imported there).
"""
from __future__ import annotations

import numpy as np

from .paired import batch_var  # noqa: F401  (re-exported: the variance of a sum over shards)

__all__ = ["batch_var", "batch_var_rows", "bias_factor", "t2_mean", "flips", "gamma_fit", "family_limits"]


def batch_var_rows(x):
    """batch_var of x (F, N, B) along the shard axis (one row per flip or replica)."""
    n = x.shape[1]
    return n / (n - 1.0) * ((x - x.mean(1, keepdims=True)) ** 2).sum(1)


def bias_factor(n):
    """(N-3)/(N-1): makes the null mean of chi2/ndf 1 for a Student t with N-1 dof."""
    return (n - 3.0) / (n - 1.0)


def t2_mean(D, S2, n):
    """chi2/ndf = mean over bins of D^2 / var, var from the sum S2 of squares and the sum D over n shards.

    Every bin counts (a bin with no spread enters through the 1e-12 floor), unlike paired.paired_hist, which drops
    bins without variance; pass float64 sums (S2 - D^2/n cancels). Meant for statistics compared against their own
    sign-flip null, where the same bins enter both."""
    var = n / (n - 1.0) * (S2 - D ** 2 / n)
    return (D ** 2 / np.maximum(var, 1e-12)).mean(-1)


def flips(nflip, n, seed=20261101):
    """Random sign vectors (nflip, n), shared by every histogram of a comparison."""
    return np.random.default_rng(seed).integers(0, 2, size=(nflip, n), dtype=np.int8).astype(np.float64) * 2 - 1


def gamma_fit(t):
    """Shape and scale matching the mean and variance of a null sample; None for a null without spread."""
    m, v = float(t.mean()), float(t.var())
    return (m * m / v, v / m) if v > 0 and m > 0 else None   # None also for an empty or NaN null


def family_limits(obs, null, alpha):
    """Per-histogram limits with family-wise rate alpha.

    obs: {name: observed statistic}; null: {name: array of the statistic under the shared flips}. Returns
    ({name: {"threshold", "p", "flag", "p_flip", "p_family", "z_null"}}, {"p_per_hist", "effective_trials",
    "empirical_tail_at_limit"}); a histogram whose null has no spread gets no threshold and no flag."""
    from scipy.special import gammaincc
    from scipy.stats import gamma
    fits = {k: gamma_fit(t) for k, t in null.items()}
    use = [k for k in null if fits[k] is not None]
    out = {}
    if not use:
        return {k: {"threshold": None, "p": None, "flag": False} for k in null}, {"p_per_hist": None}
    minp = np.stack([gammaincc(fits[k][0], null[k] / fits[k][1]) for k in use]).min(0)
    pstar = float(np.quantile(minp, alpha))
    for k in null:
        if fits[k] is None:
            out[k] = {"threshold": None, "p": None, "flag": False}
            continue
        a, sc = fits[k]
        lim, pv = float(gamma.isf(pstar, a, scale=sc)), float(gammaincc(a, obs[k] / sc))
        out[k] = {"threshold": lim, "p": pv, "flag": bool(obs[k] > lim),
                  "p_flip": float((1 + (null[k] >= obs[k]).sum()) / (len(minp) + 1)),
                  "p_family": float((1 + (minp <= pv).sum()) / (len(minp) + 1)),
                  "z_null": float((obs[k] - null[k].mean()) / null[k].std())}
    tail = float(np.mean([(null[k] > out[k]["threshold"]).mean() for k in use]))
    return out, {"p_per_hist": pstar, "effective_trials": alpha / pstar if pstar > 0 else None,
                 "empirical_tail_at_limit": tail}
