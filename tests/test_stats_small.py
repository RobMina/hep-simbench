"""Weighted clustered histograms of hepsimbench.paired and the small binned and rank helpers of hepsimbench.stats.

Each is checked against a direct evaluation, on float64 and float32 inputs, and on its edge cases (empty arms, ties,
no floor)."""
import numpy as np
import pytest

from hepsimbench import paired, stats

DTYPES = (np.float64, np.float32)


# ---------------------------------------------------------------- weighted clustered histograms

@pytest.mark.parametrize("dtype", DTYPES)
def test_weighted_clustered_counts_brute(dtype):
    rng = np.random.default_rng(3)
    ev = rng.integers(0, 40, 1500)
    idx = rng.integers(0, 8, 1500)
    w = rng.uniform(0.1, 3.0, 1500).astype(dtype)
    n, w2 = paired.clustered_counts(ev, idx, 8, weights=w)
    assert np.allclose(n, [w[idx == b].astype(float).sum() for b in range(8)], rtol=1e-12)
    brute = np.zeros(8)
    for e in range(40):
        brute += np.bincount(idx[ev == e], weights=w[ev == e].astype(float), minlength=8) ** 2
    assert np.allclose(w2, brute, rtol=1e-12)


def test_unit_weights_match_counts_exactly():
    rng = np.random.default_rng(5)
    ev, x = rng.integers(0, 30, 900), rng.uniform(0, 10, 900)
    edges = np.linspace(0, 10, 6)
    a = paired.clustered_hist(x, ev, edges)
    b = paired.clustered_hist(x, ev, edges, weights=np.ones(900))
    for u, v in zip(a, b):
        assert np.array_equal(u, v)
    idx = np.minimum((x // 2).astype(int), 4)
    assert all(np.array_equal(u, v) for u, v in zip(paired.clustered_counts(ev, idx, 5),
                                                    paired.clustered_counts(ev, idx, 5, weights=np.ones(900))))


def test_weighted_hist_feeds_paired_sumsq_and_edge_cases():
    ev = np.array([0, 0, 1, 1, 2])
    x = np.array([0.5, 0.7, 0.5, 1.5, 9.0])            # 9.0 is outside [0, 2]
    w = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    N, V, k, n = paired.clustered_hist(x, ev, [0.0, 1.0, 2.0], weights=w)
    assert np.array_equal(N, [7.0, 8.0]) and np.array_equal(V, [3.0 ** 2 + 4.0 ** 2, 8.0 ** 2])
    assert np.all(paired.paired_sumsq((N, V, k, n), (N, V, k, n), 2) == 0)
    assert np.array_equal(paired.clustered_counts([], np.array([], int), 3, weights=np.array([]))[1], np.zeros(3))
    with pytest.raises(ValueError, match="one entry"):
        paired.clustered_counts([0, 1], np.array([0, 1]), 2, weights=[1.0])
    with pytest.raises(ValueError, match="one entry"):
        paired.clustered_hist([0.5], [0], [0.0, 1.0], weights=[1.0, 2.0])


# ---------------------------------------------------------------- binned comparisons

@pytest.mark.parametrize("dtype", DTYPES)
def test_hist_summary_closed_form(dtype):
    n1 = np.array([10, 20, 0, 5], dtype)
    n2 = np.array([12, 15, 0, 9], dtype)
    c = np.array([0.5, 1.5, 2.5, 3.5], dtype)
    r = stats.hist_summary(n1, n2, c)
    assert r["status"] == "ok" and r["bins"] == 3 and r["n_ref"] == 35 and r["n_cand"] == 36
    assert r["chi2ndf"] == pytest.approx((4 / 22 + 25 / 35 + 16 / 14) / 3, rel=1e-12)
    assert r["ks"] == pytest.approx(max(abs(10 / 35 - 12 / 36), abs(30 / 35 - 27 / 36), 0.0), rel=1e-12)
    assert r["total_rel"] == pytest.approx(1 / 35)
    mu1, mu2 = (0.5 * 10 + 1.5 * 20 + 3.5 * 5) / 35, (0.5 * 12 + 1.5 * 15 + 3.5 * 9) / 36
    assert r["mean_shift_rel_width"] == pytest.approx((mu2 - mu1) / 3.0, rel=1e-12)
    assert r["max_abs_pull"] == pytest.approx(4 / np.sqrt(14), rel=1e-12)
    assert stats.hist_summary([0, 0], [0, 0], [0, 1])["status"] == "both_empty"
    assert stats.hist_summary([1, 0], [0, 0], [0, 1])["status"] == "one_empty"
    assert stats.hist_summary([3], [3], [7.0])["mean_shift_rel_width"] == 0.0   # one bin: width 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_chi2_errors(dtype):
    a, ea = np.array([10, 20, 0], dtype), np.array([1, 2, 0], dtype)
    b, eb = np.array([12, 18, 0], dtype), np.array([1, 1, 0], dtype)
    assert stats.chi2_errors(a, ea, b, eb) == (pytest.approx(4 / 2 + 4 / 5, rel=1e-6), 2)
    chi2, ndf = stats.chi2_errors(a, ea, 2 * a, 2 * ea, shape=True)
    assert chi2 == pytest.approx(0, abs=1e-12) and ndf == 1
    assert stats.chi2_errors([0, 0], [0, 0], [1, 1], [1, 1], shape=True) == (pytest.approx(np.nan, nan_ok=True), 0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_residual_summary(dtype):
    a, b = np.array([1.0, 2.0, 3.5, 0.0], dtype), np.array([1.0, 2.5, 3.0, 0.0], dtype)
    r = stats.residual_summary(a, b, tol=0.1)
    d = np.array([0.0, -0.5, 0.5, 0.0])
    assert r["n"] == 4 and r["mean"] == 0.0 and r["rms"] == pytest.approx(d.std())
    assert r["quantiles"] == pytest.approx(list(np.percentile(d, [1, 16, 50, 84, 99])))
    assert r["frac_within"] == 0.5
    rr = stats.residual_summary(a, b, rel=True, q=(50,), tol=0.01)     # b == 0 divides by 1
    assert rr["quantiles"] == pytest.approx([0.0]) and rr["frac_within"] == 0.5 and "frac_within" in rr
    e = stats.residual_summary([], [], tol=1)
    assert e["n"] == 0 and np.isnan(e["mean"]) and np.isnan(e["frac_within"]) and len(e["quantiles"]) == 5
    assert "frac_within" not in stats.residual_summary(a, b)
    assert isinstance(r["mean"], float) and stats.residual_summary(a, b)["n"] == 4
    x32 = np.random.default_rng(2).normal(size=(2, 101)).astype(np.float32)   # inputs keep their dtype
    r32 = stats.residual_summary(x32[0], x32[1])
    assert r32["mean"] == float(np.mean(x32[0] - x32[1])) and r32["rms"] == float(np.std(x32[0] - x32[1]))


# ---------------------------------------------------------------- ranks and thresholds

@pytest.mark.parametrize("dtype", DTYPES)
def test_spearman_and_ties(dtype):
    assert np.array_equal(stats.ranks(np.array([3, 1, 2, 1], dtype)), [3.0, 0.5, 2.0, 0.5])
    assert stats.spearman(np.array([1, 2, 3, 4], dtype), [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stats.spearman(np.array([1, 2, 3, 4], dtype), [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert stats.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)
    assert np.isnan(stats.spearman([1, 1, 1], [1, 2, 3]))
    assert np.isnan(stats.spearman([], [])) and np.isnan(stats.spearman([1, np.nan, 3], [1, 2, 3]))
    rng = np.random.default_rng(9)
    x, y = rng.integers(0, 6, 50).astype(dtype), rng.normal(size=50)
    loop = np.empty(50)                                 # the textbook per-value average
    order = np.argsort(x, kind="mergesort")
    loop[order] = np.arange(50.0)
    for v in np.unique(x):
        loop[x == v] = loop[x == v].mean()
    assert np.array_equal(stats.ranks(x), loop)


def test_compound_factor_and_floor_threshold():
    m, c = np.array([1.0, 2.0, 5.0]), np.array([10.0, 3.0, 1.0])
    assert stats.compound_factor(c, m) == pytest.approx((10 + 12 + 25) / (10 + 6 + 5))
    assert stats.compound_factor(np.ones(3, np.float32), np.ones(3)) == 1.0
    assert stats.compound_factor([], []) == 0.0
    assert stats.floor_threshold(None) == 2.0 and stats.floor_threshold(0.5) == 2.0
    assert stats.floor_threshold(1.0) == 3.0 and stats.floor_threshold(1.0, minimum=1.0, scale=1.5) == 1.5
