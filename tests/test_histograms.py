import numpy as np
import pytest

from aegram import EquiDepthHistogram, EquiWidthHistogram, uniform_encoder
from aegram.budget import max_buckets_for_budget
from aegram.eval import ExactColumn, make_workload

SHAPES = ["none", "quantile", "shrink", "directfit", "aegram"]
DTYPES = ["float32", "float16", "uint8"]


def build(values, B=32, shape="none", **kw):
    if shape == "aegram":
        kw.setdefault("encoder", uniform_encoder())
    return EquiWidthHistogram.build(values, B, shape=shape, **kw)


@pytest.fixture(scope="module")
def lognormal():
    rng = np.random.default_rng(0)
    return rng.lognormal(0, 1, 50_000)


def test_uniform_knots_reproduce_classical(lognormal):
    rng = np.random.default_rng(1)
    h0 = build(lognormal, 40, "none")
    h1 = build(lognormal, 40, "aegram")  # zero-init encoder -> uniform knots
    w = make_workload(np.sort(lognormal), "float", 3000, rng)
    np.testing.assert_allclose(h1.estimate_batch(w["lo"], w["hi"]), h0.estimate_batch(w["lo"], w["hi"]),
                               rtol=1e-12, atol=1e-9)


def test_quantile_spline_matches_equidepth_subbuckets():
    rng = np.random.default_rng(2)
    v = rng.beta(0.7, 2.5, 30_000)
    h = build(v, 1, "quantile")
    ed = EquiDepthHistogram.build(v, 3)
    w = make_workload(np.sort(v), "float", 2000, rng, mix={"uniform2": 1.0})
    a = h.estimate_batch(w["lo"], w["hi"])
    b = ed.estimate_batch(w["lo"], w["hi"])
    # knots sit within one fit-grid cell (1/1024 of the bucket) of the equi-depth boundaries
    assert np.max(np.abs(a - b)) / len(v) < 2e-3


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_serialization_roundtrip(lognormal, shape, dtype):
    rng = np.random.default_rng(3)
    s = rng.choice(lognormal, 5000, replace=False)
    h = build(s, 50, shape, param_dtype=dtype, table_rows=len(lognormal))
    data = h.to_bytes()
    assert len(data) == h.nbytes
    h2 = EquiWidthHistogram.from_bytes(data)
    assert h2.to_bytes() == data
    w = make_workload(np.sort(lognormal), "float", 1000, rng)
    np.testing.assert_array_equal(h.estimate_batch(w["lo"], w["hi"]), h2.estimate_batch(w["lo"], w["hi"]))
    if shape != "none":
        n_ne = h.n_nonempty
        assert h.nbytes == 53 + 4 * h.B + 4 * n_ne * {"float32": 4, "float16": 2, "uint8": 1}[dtype]


def test_full_domain_counts_only_nonnull():
    rng = np.random.default_rng(4)
    v = rng.normal(size=10_000)
    v[rng.random(10_000) < 0.3] = np.nan
    n_nn = int(np.sum(~np.isnan(v)))
    for shape in SHAPES:
        h = build(v, 20, shape)
        assert h.estimate() == pytest.approx(n_nn, rel=1e-6)
        assert h.null_rows == pytest.approx(10_000 - n_nn, rel=1e-6)
    # sampled build: scaled to the non-null share of the table
    h = build(v[:5000], 20, "quantile", table_rows=10_000)
    share = np.mean(~np.isnan(v[:5000]))
    assert h.estimate() == pytest.approx(10_000 * share, rel=1e-6)
    ed = EquiDepthHistogram.build(v, 20)
    assert ed.estimate() == pytest.approx(n_nn, rel=1e-6)


def test_int_nulls_via_null_count():
    v = np.arange(100, dtype=np.int64)
    h = EquiWidthHistogram.build(v, 10, null_count=50)
    assert h.estimate() == pytest.approx(100)
    assert h.table_rows == 150 and h.null_rows == pytest.approx(50)


@pytest.mark.parametrize("cls", [EquiWidthHistogram, EquiDepthHistogram])
def test_constant_column(cls):
    # float with NULLs
    v = np.array([2.5] * 70 + [np.nan] * 30)
    h = cls.build(v, 16)
    assert h.layout == "const"
    assert h.estimate() == pytest.approx(70)
    assert h.estimate(2.5, 2.5) == pytest.approx(70)
    assert h.estimate(2.5, 3, lo_inclusive=False) == 0.0
    assert h.estimate(1, 2.5, hi_inclusive=False) == 0.0
    assert h.estimate(3, None) == 0.0
    h2 = cls.from_bytes(h.to_bytes())
    assert h2.estimate(2.5, 2.5) == pytest.approx(70)
    # integer
    vi = np.full(40, 7, dtype=np.int64)
    hi = cls.build(vi, 16, null_count=10)
    assert hi.estimate(7, 7) == pytest.approx(40)
    assert hi.estimate(7, 8, lo_inclusive=False) == 0.0
    assert hi.estimate(None, 7, hi_inclusive=False) == 0.0
    assert hi.estimate(6.5, 7.5) == pytest.approx(40)
    np.testing.assert_allclose(hi.estimate_batch(np.array([6, 7, 8]), np.array([7, 7, 9])), [40, 40, 0])


@pytest.mark.parametrize("cls", [EquiWidthHistogram, EquiDepthHistogram])
def test_empty_and_all_null(cls):
    for v in (np.array([], dtype=float), np.full(10, np.nan)):
        h = cls.build(v, 8)
        assert h.estimate() == 0.0 and h.estimate(0, 1) == 0.0
        assert cls.from_bytes(h.to_bytes()).estimate() == 0.0


def test_inf_rejected():
    with pytest.raises(ValueError):
        EquiWidthHistogram.build(np.array([1.0, np.inf]), 4)
    with pytest.raises(ValueError):
        EquiDepthHistogram.build(np.array([1.0, -np.inf]), 4)


def test_single_nonempty_bucket_with_outlier():
    v = np.concatenate([np.zeros(999), [1e6]]).astype(float)
    for shape in SHAPES:
        h = build(v, 64, shape)
        assert h.n_nonempty == 2
        assert h.estimate() == pytest.approx(1000)
        assert h.estimate(0.0, 0.0) >= 0.0


def test_slot_matches_bruteforce_rank():
    rng = np.random.default_rng(5)
    for _ in range(20):
        v = rng.choice(rng.uniform(0, 1, rng.integers(2, 30)), size=500)
        h = build(v, int(rng.integers(5, 200)), "quantile")
        ne = h.counts > 0
        rank = np.cumsum(ne) - 1
        assert np.all(h.slot[ne] == rank[ne])
        assert np.all(h.slot[~ne] == h.n_nonempty)  # sentinel -> uniform row


def test_integer_semantics_exact_for_full_buckets():
    rng = np.random.default_rng(6)
    v = rng.integers(-1000, 1000, 20_000)
    ex = ExactColumn(v)
    for shape in ["none", "quantile"]:
        h = build(v, 2000, shape)  # every bucket holds exactly one integer
        w = make_workload(ex.sorted, "int64", 2000, rng)
        for li in (True, False):
            for hi_ in (True, False):
                est = h.estimate_batch(w["lo"], w["hi"], li, hi_)
                tru = ex.count_batch(w["lo"], w["hi"], li, hi_)
                np.testing.assert_allclose(est, tru, atol=1e-6)
    # scalar API with non-integer and out-of-dtype bounds
    h = build(v, 2000)
    assert h.estimate(-5.5, 5.5) == pytest.approx(ex.count_batch([-5], [5])[0])
    assert h.estimate(-(2**70), 2**70) == pytest.approx(20_000)


def test_budget_search_uses_real_sizes(lognormal):
    rng = np.random.default_rng(7)
    s = rng.choice(lognormal, 5000, replace=False)
    for budget in (300, 1000, 4096):
        for make in (
            lambda b: build(s, b, "none"),
            lambda b: build(s, b, "quantile", param_dtype="uint8"),
            lambda b: build(s, b, "quantile", param_dtype="float32"),
            lambda b: EquiDepthHistogram.build(s, b),
        ):
            B, h = max_buckets_for_budget(make, budget)
            assert len(h.to_bytes()) <= budget < len(make(B + 1).to_bytes())


def test_equidepth_roundtrip_and_ints():
    rng = np.random.default_rng(8)
    v = rng.zipf(1.5, 20_000).astype(np.int64)
    ed = EquiDepthHistogram.build(v, 32)
    ed2 = EquiDepthHistogram.from_bytes(ed.to_bytes())
    w = make_workload(np.sort(v), "int64", 500, rng)
    np.testing.assert_array_equal(ed.estimate_batch(w["lo"], w["hi"]), ed2.estimate_batch(w["lo"], w["hi"]))
    assert ed.estimate() == pytest.approx(20_000)
