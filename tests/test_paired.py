"""hepsimbench.paired, .nulls, .match and the histogram-input and fraction helpers of .stats.

Each estimator is checked against a direct (brute-force or textbook) evaluation, on float64 and float32 inputs (the
fast arm's dtype must not change a verdict), and on its edge cases (zero reference, one unit, empty clusters)."""
import numpy as np
import pytest

from hepsimbench import match, nulls, paired, stats
from hepsimbench import score as S

DTYPES = (np.float64, np.float32)


def _pairs(rng, n=400, shape=(), scale=1.1):
    a = rng.poisson(3.0, (n,) + shape).astype(float)
    b = rng.poisson(3.0 * scale, (n,) + shape).astype(float)
    return a, b


# ---------------------------------------------------------------- batch_var and paired_ratio

def test_batch_var_is_variance_of_the_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 7))
    n = 50
    assert np.allclose(paired.batch_var(x), n * x.var(0, ddof=1), rtol=1e-13)
    # the variance of a sum of n iid units estimates n var(x); averaged over many draws it matches
    est = np.mean([paired.batch_var(rng.normal(size=20)) for _ in range(4000)])
    assert est == pytest.approx(20.0, rel=0.05)


@pytest.mark.parametrize("dtype", DTYPES)
def test_paired_ratio_event_units(dtype):
    rng = np.random.default_rng(2)
    a, b = _pairs(rng)
    q = paired.paired_ratio(a.astype(dtype), b.astype(dtype))
    n, A, B = len(a), a.sum(), b.sum()
    r = B / A
    assert q["units"] == n and q["status"] == "ok"
    assert q["ratio"] == pytest.approx(r, rel=1e-15)
    # the textbook delta-method forms the copies used: sqrt(n var(b - r a, ddof=1)) / A and std * sqrt(n) / A
    assert q["ratio_se"] == pytest.approx(np.sqrt(n * np.var(b - r * a, ddof=1)) / A, rel=1e-13)
    assert q["ratio_se"] == pytest.approx(np.std(b - r * a, ddof=1) * np.sqrt(n) / A, rel=1e-13)
    assert q["difference"] == B - A
    assert q["difference_se"] == pytest.approx(np.sqrt(n * np.var(b - a, ddof=1)), rel=1e-13)


def test_paired_ratio_identical_arms_and_scaling():
    x = np.array([0., 1., 3., 0., 2., 5.])
    same = paired.paired_ratio(x, x)
    assert same["ratio"] == 1 and same["ratio_se"] == 0 and same["difference_se"] == 0
    scaled = paired.paired_ratio(x, 2 * x)
    assert scaled["ratio"] == 2 and scaled["ratio_se"] == pytest.approx(0, abs=1e-15)


def test_paired_ratio_undefined():
    z = paired.paired_ratio(np.zeros(3), np.ones(3))
    assert z["status"] == "undefined_zero_reference" and z["ratio"] is None and z["ratio_se"] is None
    assert z["difference"] == 3
    one = paired.paired_ratio([2.0], [3.0])
    assert one["ratio"] == 1.5 and one["ratio_se"] is None and one["difference_se"] is None
    assert paired.paired_ratio([1.0, np.nan], [1.0, 1.0])["ratio"] is None   # NaN propagates, reported undefined
    with pytest.raises(ValueError):
        paired.paired_ratio([1.0, 2.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_paired_ratio_clustered_matches_cluster_totals(dtype):
    rng = np.random.default_rng(3)
    a, b = _pairs(rng, 600)
    g = rng.integers(0, 17, 600)
    q = paired.paired_ratio(a.astype(dtype), b.astype(dtype), clusters=g)
    ga = np.bincount(g, weights=a)
    gb = np.bincount(g, weights=b)
    G = len(ga)
    r = gb.sum() / ga.sum()
    assert q["units"] == G
    # the uncentred shard-residual form of the beam and veto copies (the residual sums to zero)
    assert q["ratio_se"] == pytest.approx(np.sqrt(G / (G - 1) * np.sum((gb - r * ga) ** 2)) / ga.sum(), rel=1e-12)
    assert q["difference_se"] == pytest.approx(np.sqrt(G * np.var(gb - ga, ddof=1)), rel=1e-12)
    # string labels cluster the same way
    q2 = paired.paired_ratio(a, b, clusters=np.array([f"s{i:02d}" for i in g]))
    assert q2["ratio_se"] == pytest.approx(q["ratio_se"], rel=1e-12)


def test_paired_ratio_exposure():
    stock, fast, exposure = np.array([10., 20.]), np.array([12., 22.]), np.array([100., 100.])
    q = paired.paired_ratio(stock, fast, exposure=exposure)
    assert q["ratio"] == pytest.approx(34 / 30)
    assert q["difference"] == pytest.approx(4 / 200)
    # residual d - delta e is zero for equal shifts on equal exposure
    assert q["difference_se"] == pytest.approx(0, abs=1e-15)
    rng = np.random.default_rng(4)
    s, f = _pairs(rng, 30)
    e = rng.integers(50, 150, 30).astype(float)
    q = paired.paired_ratio(s, f, exposure=e)
    delta = (f.sum() - s.sum()) / e.sum()
    G = 30
    ref = np.sqrt(G / (G - 1) * np.sum((f - s - delta * e) ** 2)) / e.sum()
    assert q["difference_se"] == pytest.approx(ref, rel=1e-12)


def test_paired_ratio_per_bin():
    rng = np.random.default_rng(5)
    a, b = _pairs(rng, 40, (6,))
    a[:, 5] = 0
    q = paired.paired_ratio(a, b)
    assert isinstance(q["ratio"], np.ndarray) and q["ratio"].shape == (6,)
    for j in range(5):
        one = paired.paired_ratio(a[:, j], b[:, j])
        assert q["ratio"][j] == pytest.approx(one["ratio"], rel=1e-15)
        assert q["ratio_se"][j] == pytest.approx(one["ratio_se"], rel=1e-13)
        assert q["difference_se"][j] == pytest.approx(one["difference_se"], rel=1e-13)
    assert np.isnan(q["ratio"][5]) and np.isnan(q["ratio_se"][5])


@pytest.mark.parametrize("dtype", DTYPES)
def test_paired_mean(dtype):
    rng = np.random.default_rng(6)
    a = rng.normal(5, 1, 300)
    b = a + rng.normal(0.1, 0.3, 300)
    q = paired.paired_mean(a.astype(dtype), b.astype(dtype))
    a, b = a.astype(dtype).astype(float), b.astype(dtype).astype(float)
    d = b - a
    assert q["difference"] == pytest.approx(d.mean(), rel=1e-12)
    assert q["difference_se"] == pytest.approx(d.std(ddof=1) / np.sqrt(len(d)), rel=1e-12)
    r = b.mean() / a.mean()
    assert q["ratio"] == pytest.approx(r, rel=1e-14)
    assert q["ratio_se"] == pytest.approx((b - r * a).std(ddof=1) / (np.sqrt(len(d)) * a.mean()), rel=1e-12)
    # clustered: the ratio-estimator error of a clustered mean
    g = np.repeat(np.arange(30), 10)
    qc = paired.paired_mean(a, b, clusters=g)
    D = np.bincount(g, weights=d)
    m = np.bincount(g).astype(float)
    ref = np.sqrt(30 / 29 * np.sum((D - d.mean() * m) ** 2)) / len(d)
    assert qc["units"] == 30 and qc["difference_se"] == pytest.approx(ref, rel=1e-12)


# ---------------------------------------------------------------- paired histograms and shapes

def test_paired_hist_null_mean_and_identity():
    rng = np.random.default_rng(7)
    S_ = 12
    vals = []
    for _ in range(300):
        truth = rng.poisson(50, (S_, 10)).astype(float)
        a = truth + rng.normal(0, 3, truth.shape)
        b = truth + rng.normal(0, 3, truth.shape)
        vals.append(paired.paired_hist(a, b)["chi2_ndf"])
    assert np.mean(vals) == pytest.approx((S_ - 1) / (S_ - 3), rel=0.08)
    h = rng.poisson(5, (5, 4)).astype(float)
    same = paired.paired_hist(h, h)
    assert same["identical"] and same["ndf"] == 0 and same["chi2"] == 0.0
    with pytest.raises(ValueError):
        paired.paired_hist(h[:1], h[:1])


def test_paired_hist_agrees_with_score_shards():
    rng = np.random.default_rng(8)
    a, b = rng.poisson(20, (6, 8)), rng.poisson(21, (6, 8))
    edges = list(range(9))
    ref = {"edges": edges, "shards": {str(i): a[i].tolist() for i in range(6)}}
    cand = {"edges": edges, "shards": {str(i): b[i].tolist() for i in range(6)}}
    st = S.statistic(ref, cand)
    ph = paired.paired_hist(a, b, min_count=1e-300)
    assert st["chi2"] == ph["chi2"] and st["ndf"] == ph["ndf"]


def test_merge_tail_and_paired_shape():
    R = np.array([[50., 30., 10., 3., 1.], [40., 20., 12., 4., 0.]])
    F, Rm, groups = paired.merge_tail(R.copy(), R, min_ref=25)
    assert sum(groups, []) == list(range(5)) and np.all(Rm.sum(0)[:-1] >= 25)
    rng = np.random.default_rng(9)
    R = rng.poisson(40, (10, 6)).astype(float)
    same = paired.paired_shape(R, R)
    assert same["ndf"] == 0 and np.isnan(same["chi2_ndf"])
    F = R + rng.normal(0, 2, R.shape)
    s = paired.paired_shape(F, R)
    assert s["ndf"] > 0 and s["chi2_ndf_null"] == pytest.approx(9 / 7)


# ---------------------------------------------------------------- jackknife

def test_jackknife_ratio_matches_generic_jackknife():
    rng = np.random.default_rng(10)
    num, den = rng.poisson(4, 200).astype(float), rng.poisson(5, 200).astype(float) + 1
    g = rng.integers(0, 9, 200)
    r, e = paired.jackknife_ratio(num, den, g)
    assert r == pytest.approx(num.sum() / den.sum())
    assert e == pytest.approx(paired.jackknife(lambda m: num[m].sum() / den[m].sum(), g), rel=1e-12)
    # a mean: den = ones
    _, em = paired.jackknife_ratio(num, np.ones_like(num), g)
    assert em == pytest.approx(paired.jackknife(lambda m: num[m].mean(), g), rel=1e-12)
    assert paired.jackknife_ratio(num, np.zeros_like(num), g) == (None, None)
    assert paired.jackknife_ratio(num, den, np.zeros(200))[1] is None
    assert np.isnan(paired.jackknife(lambda m: 0.0, np.zeros(5)))


# ---------------------------------------------------------------- bootstrap of shapes

def test_bootstrap_shapes():
    rng = np.random.default_rng(11)
    a = rng.poisson(30, (8, 5)).astype(float)
    b = a.copy()
    r = paired.bootstrap_shapes(a, b, replicas=200, seed=3, batch_size=64)
    assert r["rate_ratio"]["value"] == 1.0 and r["shape"]["total_variation"] == 0.0
    assert r["rate_ratio"]["percentile_ci"] == [1.0, 1.0]
    again = paired.bootstrap_shapes(a, b * 1.5, replicas=200, seed=3, batch_size=64)
    assert again["rate_ratio"]["value"] == pytest.approx(1.5)
    assert again["shape"]["total_variation"] == pytest.approx(0.0, abs=1e-15)
    z = np.zeros_like(a)
    empty = paired.bootstrap_shapes(z, a, replicas=10, seed=1)
    assert empty["rate_ratio"]["status"] == "undefined_observed_zero_total"
    for bad in (dict(replicas=1), dict(batch_size=0), dict(confidence=1.0), dict(seed=-1)):
        with pytest.raises(ValueError):
            paired.bootstrap_shapes(a, b, **bad)
    with pytest.raises(ValueError):
        paired.bootstrap_shapes(-a, b)


# ---------------------------------------------------------------- ECDF shift

@pytest.mark.parametrize("dtype", DTYPES)
def test_cdf_shift(dtype):
    rng = np.random.default_rng(12)
    ts = rng.normal(10, 2, 20000)
    tf = ts + 0.1      # linearised in the shift: small against the width
    shift, err = paired.cdf_shift(tf.astype(dtype), ts.astype(dtype), window=0.5)
    assert np.allclose(shift, 0.1, atol=0.02) and np.all(err > 0)
    same, err0 = paired.cdf_shift(ts, ts, cf=np.arange(len(ts)), cs=np.arange(len(ts)))
    assert np.all(same == 0) and np.all(err0 == 0)   # paired by cluster: identical arms cancel exactly


# ---------------------------------------------------------------- clustered histograms

def test_clustered_counts_and_hist():
    rng = np.random.default_rng(13)
    ev = rng.integers(0, 50, 2000)
    x = rng.uniform(0, 10, 2000)
    edges = np.linspace(0, 10, 11)
    idx = np.searchsorted(edges, x, side="right") - 1
    n, w2 = paired.clustered_counts(ev, idx, 10)
    N, V, k, c = paired.clustered_hist(x, ev, edges)
    assert np.array_equal(n, N) and np.array_equal(w2, V)
    brute = np.zeros(10)
    for e in range(50):
        brute += np.bincount(idx[ev == e], minlength=10) ** 2
    assert np.array_equal(w2, brute)
    # one entry per cluster: the Poisson variance
    n1, w1 = paired.clustered_counts(np.arange(2000), idx, 10)
    assert np.array_equal(n1, w1)
    assert np.array_equal(paired.clustered_counts([], np.array([], int), 4)[1], np.zeros(4))
    # paired_sumsq: zero against itself, the brute sum otherwise
    assert np.all(paired.paired_sumsq((N, V, k, c), (N, V, k, c), 10) == 0)
    x2 = x + rng.normal(0, 0.3, 2000)
    h2 = paired.clustered_hist(x2, ev, edges)
    idx2 = np.searchsorted(edges, x2, side="right") - 1
    keep = (idx2 >= 0) & (idx2 < 10)
    brute = np.zeros(10)
    for e in range(50):
        brute += (np.bincount(idx[ev == e], minlength=10)
                  - np.bincount(idx2[(ev == e) & keep], minlength=10)) ** 2
    assert np.allclose(paired.paired_sumsq((N, V, k, c), h2, 10), brute)


def test_score_clustered_kind():
    edges = [0, 1, 2, 3]
    ref = {"edges": edges, "counts": [10, 20, 5], "sumw2": [30, 60, 15]}
    cand = {"edges": edges, "counts": [12, 18, 5], "sumw2": [36, 54, 15]}
    st = S.statistic(ref, cand)
    assert st["kind"] == "clustered" and st["ndf"] == 3
    assert st["chi2"] == pytest.approx(4 / 66 + 4 / 114)
    sh = S.statistic(ref, cand, mode="shape")
    assert sh["kind"] == "clustered_shape" and sh["ndf"] == 2
    # Poisson sumw2 (one entry per cluster) reproduces the counts statistic
    pois = lambda h: dict(h, sumw2=h["counts"])
    assert S.statistic(pois(ref), pois(cand))["chi2"] == pytest.approx(
        S.statistic({"edges": edges, "counts": ref["counts"]}, {"edges": edges, "counts": cand["counts"]})["chi2"])
    with pytest.raises(S.ScoreError):
        S.statistic(ref, {"edges": edges, "counts": [1, 2, 3]})
    with pytest.raises(S.ScoreError):
        S.kind_of({"edges": edges, "shards": {"a": [1, 2, 3]}, "sumw2": [1, 2, 3]})


def test_chi2ndf_and_binomial_ratio():
    v, ndf = paired.chi2ndf([10, 0, 5], [12, 0, 5])
    assert ndf == 2 and v == pytest.approx(4 / 22 / 2)
    r = paired.binomial_ratio(50, 100, 55, 100)
    assert r["ratio"] == pytest.approx(1.1)
    assert r["ratio_err"] == pytest.approx(1.1 * np.hypot(0.05 / 0.5, np.sqrt(0.55 * 0.45 / 100) / 0.55))


# ---------------------------------------------------------------- sign-flip nulls and family-wise limits

def test_nulls():
    rng = np.random.default_rng(14)
    n = 16
    f = nulls.flips(500, n, seed=1)
    assert f.shape == (500, n) and set(np.unique(f)) == {-1.0, 1.0}
    assert np.array_equal(f, nulls.flips(500, n, seed=1))
    d = rng.normal(0, 1, (n, 12))
    D, S2 = d.sum(0), (d ** 2).sum(0)
    assert np.allclose(nulls.t2_mean(D, S2, n), (D ** 2 / nulls.batch_var(d)).mean(), rtol=1e-12)
    x = rng.normal(size=(3, n, 4))
    assert np.allclose(nulls.batch_var_rows(x), np.stack([nulls.batch_var(r) for r in x]))
    assert nulls.bias_factor(13) == pytest.approx(10 / 12)
    assert nulls.gamma_fit(np.ones(5)) is None
    pytest.importorskip("scipy")
    null = {}
    obs = {}
    for k in range(5):
        dk = rng.normal(0, 1, (n, 10))
        fd = f @ dk
        fs = np.broadcast_to((dk ** 2).sum(0), fd.shape)
        null[f"h{k}"] = nulls.t2_mean(fd, fs, n)
        obs[f"h{k}"] = float(nulls.t2_mean(dk.sum(0), (dk ** 2).sum(0), n))
    obs["h4"] = 50.0
    lim, fam = nulls.family_limits(obs, null, 0.05)
    assert lim["h4"]["flag"] and not any(lim[f"h{k}"]["flag"] for k in range(4))
    assert 0 < fam["p_per_hist"] <= 0.05
    none, _ = nulls.family_limits({"a": 1.0}, {"a": np.ones(10)}, 0.05)
    assert none["a"] == {"threshold": None, "p": None, "flag": False}


# ---------------------------------------------------------------- joins and KS

def test_join_lookup():
    ka = np.array([[1, 2, 3], [1, 2, 4], [2, 0, 0]])
    kb = np.array([[2, 0, 0], [9, 9, 9], [1, 2, 3]])
    ia, ib = match.join(ka, kb)
    assert np.array_equal(ka[ia], kb[ib]) and len(ia) == 2
    v = match.lookup(ka, kb, [10., 20., 30.])
    assert v[0] == 30 and np.isnan(v[1]) and v[2] == 10
    assert np.all(np.isnan(match.lookup(ka, np.empty((0, 3), int), [])))
    big = np.array([[2 ** 40, -5], [3, 2 ** 50]])   # no packing limits
    ia, ib = match.join(big, big[::-1])
    assert np.array_equal(big[ia], big[::-1][ib]) and len(ia) == 2


def test_ks_matches_scipy():
    st = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(15)
    for shift in (0.0, 0.05, 0.3):
        a, b = rng.normal(0, 1, 3000), rng.normal(shift, 1, 2500)
        d, p = match.ks_2samp(a, b)
        ref = st.ks_2samp(a, b)
        assert d == pytest.approx(ref.statistic, abs=1e-12)
        assert p == pytest.approx(ref.pvalue, abs=0.02)
    assert all(np.isnan(match.ks_2samp([], [1.0])))


# ---------------------------------------------------------------- stats: fractions and histogram input

def test_jeffreys_and_fraction():
    st = pytest.importorskip("scipy.stats")
    lo, hi = stats.jeffreys(3, 40)
    assert lo == pytest.approx(st.beta.ppf(0.15865, 3.5, 37.5)) and hi == pytest.approx(st.beta.ppf(0.84135, 3.5, 37.5))
    assert stats.jeffreys(0, 10)[0] == 0.0 and stats.jeffreys(10, 10)[1] == 1.0
    assert all(np.isnan(stats.jeffreys(0, 0)))
    f = stats.fraction([True, False, False, True], weights=[1, 1, 2, 0])
    assert f["k"] == 2 and f["frac"] == 0.5 and f["frac_weighted"] == pytest.approx(0.25)


def test_mpv_fit_hist_and_sample_fit():
    pytest.importorskip("scipy")
    from scipy.stats import moyal
    x = moyal.rvs(loc=4.0, scale=0.6, size=200_000, random_state=16)
    edges = np.linspace(0, 15, 301)
    h, _ = np.histogram(x, edges)
    r = stats.mpv_fit_hist(h, edges)
    assert r["valid"] and r["reason"] is None and r["mpv"] == pytest.approx(4.0, abs=0.03)
    assert stats.mpv_fit_hist(np.zeros(300), edges)["reason"] == "invalid_or_insufficient_histogram"
    assert stats.mpv_fit(x, 0, 15, 300)[0] == pytest.approx(r["mpv"], abs=0.05)
    m, e = stats.hist_median(h, edges)
    assert m == pytest.approx(np.median(x), abs=0.05) and e > 0
    assert np.isnan(stats.hist_median(np.ones(10), np.arange(11.0))[0])


def test_ratio_bands_on_histograms():
    rng = np.random.default_rng(17)
    ref = rng.normal(0, 1, 200_000)
    same = rng.normal(0, 1, 200_000)
    wide = rng.normal(0, 1.2, 200_000)
    edges = np.linspace(-6, 6, 241)
    hr, hs, hw = (np.histogram(v, edges)[0] for v in (ref, same, wide))
    good, bad = stats.ratio_band_hist(hs, hr, edges), stats.ratio_band_hist(hw, hr, edges)
    assert good["valid"] and bad["valid"] and good["nbins_used"] == 20
    assert good["max_abs_dev_minus_2sigma"] < 0.01 < bad["max_abs_dev_minus_2sigma"]
    assert stats.ratio_band_hist(np.zeros(240), hr, edges)["reason"] == "invalid_or_empty_histogram"
    g2, b2 = stats.ratio_band_content(hs, hr, edges, -3, 3), stats.ratio_band_content(hw, hr, edges, -3, 3)
    assert g2["nbins_used"] == 20 and g2["max_abs_dev_minus_2sigma"] < 0.01 < b2["max_abs_dev_minus_2sigma"]
    assert stats.ratio_band_content(hs[:10], hr[:10], edges[:11], -6, -5)["nbins_used"] == 0


def test_chi2_uu_and_tri_disc():
    rng = np.random.default_rng(18)
    a = rng.poisson(200, 30).astype(float)
    c2, ndf = stats.chi2_uu(a, a)
    assert c2 == 0.0 and ndf == 29
    assert stats.chi2_uu(np.zeros(3), a[:3]) == (0.0, 0)
    # same parent, different sizes: the bias-corrected distance averages to zero
    p = rng.uniform(1, 5, 25)
    p /= p.sum()
    d = [float(stats.tri_disc(rng.multinomial(2000, p), rng.multinomial(20000, p))) for _ in range(400)]
    assert abs(np.mean(d)) < 3 * np.std(d) / np.sqrt(len(d))
    many = stats.tri_disc(rng.multinomial(2000, p, size=4), rng.multinomial(20000, p))
    assert many.shape == (4,)


def test_paired_ratio_exact_zero_for_proportional_counts():
    rng = np.random.default_rng(19)
    a = rng.poisson(7, (9, 4)).astype(float) + 1
    q = paired.paired_ratio(a, 3 * a)
    assert np.all(q["ratio"] == 3) and np.all(q["ratio_se"] == 0)
    e = rng.integers(10, 30, 9).astype(float)
    s = np.outer(e, [1.0, 2.0, 0.0, 5.0])
    q = paired.paired_ratio(s, 2 * s, exposure=e)      # difference exactly proportional to the exposure
    assert np.all(q["difference_se"] == 0)
    assert np.array_equal(q["difference"], np.array([1.0, 2.0, 0.0, 5.0]))


def test_paired_ratio_sparse_units():
    rng = np.random.default_rng(20)
    a, b = _pairs(rng, 50)
    a[:20] = 0
    b[:20] = 0
    full = paired.paired_ratio(a, b)
    sparse = paired.paired_ratio(a[20:], b[20:], units=50)
    for k in ("ratio", "ratio_se", "difference", "difference_se"):
        assert sparse[k] == pytest.approx(full[k], rel=1e-12)
    assert sparse["units"] == 50
    with pytest.raises(ValueError):
        paired.paired_ratio(a, b, units=10)


def test_index_of():
    table = np.array([[5, 1], [2, 9], [7, 7]])
    q = np.array([[2, 9], [0, 0], [7, 7], [5, 1]])
    assert match.index_of(q, table).tolist() == [1, -1, 2, 0]
    u = np.zeros(3, dtype=[("a", "u8"), ("b", "u8")])
    u["a"] = [2 ** 63 + 5, 1, 2 ** 64 - 1]
    assert match.index_of(u[::-1], u).tolist() == [2, 1, 0]
    assert match.index_of(q, np.empty((0, 2), np.int64)).tolist() == [-1] * 4
    with pytest.raises(ValueError, match="ambiguous"):
        match.index_of(q, np.array([[1, 1], [1, 1]]))


def test_jackknife_se_mean_se_chi2_normalized():
    r = np.array([1.0, 2.0, 4.0])
    assert paired.jackknife_se(r) == pytest.approx(np.sqrt(2 / 3 * ((r - r.mean()) ** 2).sum()))
    rr = np.stack([r, 2 * r], axis=1)
    assert np.allclose(paired.jackknife_se(rr), [paired.jackknife_se(r), 2 * paired.jackknife_se(r)])
    m, e = stats.mean_se([1.0, 2.0, 3.0])
    assert m == 2.0 and e == pytest.approx(1 / np.sqrt(3))
    assert np.isnan(stats.mean_se([1.0])[1]) and np.isnan(stats.mean_se([])[0])
    h = np.array([10, 20, 30])
    assert stats.chi2_normalized(h, 2 * h) == (0.0, 3)
    assert np.isnan(stats.chi2_normalized(h, 0 * h)[0])


def test_bootstrap_and_shard_hist():
    x = np.arange(10.0)
    reps = paired.bootstrap(lambda i: x[i].mean(), 10, n_boot=50, seed=7)
    rng = np.random.default_rng(7)
    assert reps == [x[rng.integers(0, 10, 10)].mean() for _ in range(50)]

    def fails(i):
        raise RuntimeError
    assert paired.bootstrap(fails, 5, n_boot=3) == []
    h = paired.shard_hist([0, 0, 1, 2], [0.5, 1.5, 0.5, 2.5], [0, 1, 2, 3], 3)
    assert h.tolist() == [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
    assert list(S.shards_entry(h)) == ["b00000", "b00001", "b00002"]


def test_as_void_empty_keys():
    assert match.as_void(np.empty((0, 3), np.int64)).shape == (0,)
    assert match.as_void(np.empty(0, np.int64)).shape == (0,)
    assert match.as_void(np.arange(3)).shape == (3,)


# ---------------------------------------------------------------- review follow-ups

def test_jackknife_accepts_list_groups():
    x = np.array([1.0, 2.0, 5.0, 9.0])
    assert paired.jackknife(lambda m: x[m].mean(), [0, 0, 1, 1]) == paired.jackknife(lambda m: x[m].mean(), np.array([0, 0, 1, 1])) > 0


def test_clustered_key_guards():
    with pytest.raises(ValueError):
        paired.clustered_counts(np.array([2 ** 62]), np.array([3]), 10)
    with pytest.raises(ValueError):
        paired.clustered_counts(np.array([1]), np.array([10]), 10)
    with pytest.raises(ValueError):
        paired.clustered_hist([0.5], np.array([0.5]), [0, 1])
    n, w = paired.clustered_counts(np.array([1.0, 1.0, 2.0]), np.array([0, 0, 1]), 2)   # integral float ids
    assert n.tolist() == [2, 1] and w.tolist() == [4, 1]
    n, w = paired.clustered_counts(np.array([-1, -1]), np.array([1, 1]), 2)
    assert w.tolist() == [0, 4]


def test_cdf_shift_needs_both_or_no_clusters():
    with pytest.raises(ValueError):
        paired.cdf_shift([1.0, 2.0], [1.0, 2.0], cf=[0, 1])


def test_cluster_index_multicolumn():
    rng = np.random.default_rng(21)
    run, ev = rng.integers(0, 3, 300), rng.integers(0, 40, 300)
    a, b = _pairs(rng, 300)
    q2 = paired.paired_ratio(a, b, clusters=np.column_stack([run, ev]))
    q1 = paired.paired_ratio(a, b, clusters=run * 1000 + ev)
    assert q2["units"] == q1["units"] and q2["ratio_se"] == pytest.approx(q1["ratio_se"], rel=1e-12)


def test_ratio_band_content_tie_grouping():
    hr = np.array([10.0, 10.0, 10.0, 10.0])
    r = stats.ratio_band_content(hr, hr, np.arange(5.0), 0, 4, nbins=2, min_ref=20)
    assert r["nbins_used"] == 2 and r["max_abs_dev"] == 0.0


def test_tri_disc_unbiased_small_samples():
    rng = np.random.default_rng(22)
    for k, A, B in ((2, 100, 100), (5, 200, 2000)):
        p = np.full(k, 1.0 / k)
        d = np.array([float(stats.tri_disc(rng.multinomial(A, p), rng.multinomial(B, p))) for _ in range(5000)])
        old_bias = (1 / A + 1 / B) / 2          # what subtracting the Poisson variance left behind
        assert abs(d.mean()) < 0.25 * old_bias


def test_degenerate_inputs():
    assert nulls.gamma_fit(np.array([])) is None and nulls.gamma_fit(np.array([np.nan, 1.0])) is None
    pytest.importorskip("scipy")
    with pytest.raises(ValueError):
        stats.jeffreys(5, 3)
    a = np.random.default_rng(23).poisson(20, (5, 3)).astype(float)
    assert paired.bootstrap_shapes(a, a, replicas=np.int64(20), seed=np.int64(1))["rate_ratio"]["value"] == 1.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_paired_hist_and_clustered_dtypes(dtype):
    rng = np.random.default_rng(24)
    a = rng.poisson(30, (8, 6)).astype(dtype)
    b = (a + rng.integers(-2, 3, a.shape)).clip(0).astype(dtype)
    r64 = paired.paired_hist(a.astype(float), b.astype(float))
    r = paired.paired_hist(a, b)
    assert r["chi2"] == r64["chi2"] and r["ndf"] == r64["ndf"]
    x = rng.normal(0, 1, 500).astype(dtype)
    N, V, _, _ = paired.clustered_hist(x, rng.integers(0, 50, 500), np.linspace(-3, 3, 13))
    assert N.sum() == np.sum(np.abs(x.astype(float)) <= 3) and np.all(V >= N)
