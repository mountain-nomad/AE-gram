"""Exact quantile knots, atom statistics, quantile-residual and routed encoders."""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from aegram import EquiWidthHistogram
from aegram.domain import FloatDomain, IntDomain
from aegram.encoder import (
    RoutedEncoder, ResidualEncoder, encoder_from_manifest, residual_head, uniform_encoder, zero_residual_encoder,
)
from aegram.features import FINE_GRID, n_residual_features, residual_feature_spec
from aegram.inputs import BucketInputs, PrecomputedInputs
from aegram.spline import MIN_KNOT_GAP, check_valid, make_valid


def _inputs(values, B, kind="float"):
    v = np.sort(np.asarray(values))
    if kind == "float":
        dom = FloatDomain(v[0], v[-1], B)
    else:
        dom = IntDomain(int(v[0]), int(v[-1]), B, kind)
    pos, st, en = dom.bucket_ranges(v)
    ne = np.flatnonzero(en > st)
    return dom, v, BucketInputs(dom, v, pos, st, en, ne, np.full(len(ne), 100.0))


def _float_columns():
    rng = np.random.default_rng(0)
    yield rng.normal(size=3000)
    yield np.round(rng.normal(size=3000), 1)  # many ties
    yield np.concatenate([rng.uniform(size=500), np.full(400, 0.25), np.full(7, 0.9)])
    yield rng.uniform(size=5)


@pytest.mark.parametrize("col", list(_float_columns()))
@pytest.mark.parametrize("B", [1, 7, 64])
def test_float_quantiles_are_type1(col, B):
    dom, v, inp = _inputs(col, B)
    q = inp.quantile_knots()
    check_valid(q, "float64")
    for r, b in enumerate(inp.buckets):
        t = np.sort(dom.pos(v[inp.starts[b]:inp.ends[b]]) - b)
        n = len(t)
        raw = [t[-(-j * n // 3) - 1] for j in (1, 2)]
        want = make_valid(np.array([raw[0], 1 / 3, raw[1], 2 / 3]))
        assert np.array_equal(q[r], want)


def _brute_int_quantile(vals_in_bucket, edge, width, j):
    vals = sorted(int(x) for x in vals_in_bucket)
    n = len(vals)
    c = Fraction(j * n, 3)
    L = 0
    for value, m in sorted(Counter(vals).items()):
        if L < c <= L + m:
            return (Fraction(value - edge) + (c - L) / m) / width
        L += m
    raise AssertionError


@pytest.mark.parametrize("kind,lo", [("int64", -5000), ("int64", 2**62), ("uint64", 2**64 - 10**6)])
@pytest.mark.parametrize("B", [1, 3, 40])
def test_int_quantiles_invert_unit_spread_ecdf(kind, lo, B):
    rng = np.random.default_rng(1)
    nd = np.int64 if kind == "int64" else np.uint64
    base = rng.zipf(1.7, 2000) % 50_000
    vals = (np.array([lo], dtype=object) + base.astype(object)).astype(nd)
    dom, v, inp = _inputs(vals, B, kind)
    q = inp.quantile_knots()
    check_valid(q, "float64")
    edges = [int(dom.lo) + int(e) for e in dom.edges]
    for r, b in enumerate(inp.buckets):
        seg = v[inp.starts[b]:inp.ends[b]]
        w = int(dom.widths[b])
        raw = [float(_brute_int_quantile(seg, edges[b], w, j)) for j in (1, 2)]
        want = make_valid(np.array([raw[0], 1 / 3, raw[1], 2 / 3]))
        np.testing.assert_allclose(q[r], want, rtol=0, atol=1e-12)
        # the knot really sits on the unit-spread ECDF at level j/3 (unless clamped)
        F = dom.ecdf_on_grid(inp.pos, inp.starts, inp.ends, np.array([b]), np.array(raw))[0]
        np.testing.assert_allclose(F, [1 / 3, 2 / 3], atol=1e-9)


def test_full_uint64_span_quantiles():
    vals = np.array([0, 1, 2, 2**63, 2**64 - 2, 2**64 - 1] * 3, dtype=np.uint64)
    dom, v, inp = _inputs(vals, 2, "uint64")
    q = inp.quantile_knots()
    check_valid(q, "float64")
    assert np.all(np.isfinite(q))


@pytest.mark.parametrize("col", list(_float_columns()))
def test_atom_stats_brute_force(col):
    dom, v, inp = _inputs(col, 16)
    J, u = inp.atom_stats()
    assert np.all(u == 0.0)
    for r, b in enumerate(inp.buckets):
        seg = v[inp.starts[b]:inp.ends[b]]
        assert J[r] == max(Counter(seg.tolist()).values()) / len(seg)


def test_atom_stats_int_unit_width():
    vals = np.array([1, 1, 1, 2, 5, 9, 9, 100], dtype=np.int64)
    dom, v, inp = _inputs(vals, 4, "int64")  # span 100 -> widths 25; buckets 0 and 3 non-empty
    J, u = inp.atom_stats()
    assert inp.buckets.tolist() == [0, 3]
    np.testing.assert_allclose(u, [1 / 25, 1 / 25])
    assert J.tolist() == [3 / 7, 1.0]


def _columns_for_build():
    rng = np.random.default_rng(5)
    yield rng.lognormal(size=5000)
    yield np.concatenate([rng.uniform(0, 10, 3000), np.full(2000, 3.0)])
    yield rng.zipf(1.5, 5000).astype(np.int64)
    yield (rng.integers(0, 2**40, 5000) * 1000).astype(np.uint64)


@pytest.mark.parametrize("col", list(_columns_for_build()))
@pytest.mark.parametrize("pdt", ["float32", "float16", "uint8"])
def test_zero_residual_reproduces_quantile_exactly(col, pdt):
    hq = EquiWidthHistogram.build(col, 32, shape="quantile", param_dtype=pdt)
    for atoms in (True, False):
        he = EquiWidthHistogram.build(col, 32, shape="aegram", encoder=zero_residual_encoder(32, atoms), param_dtype=pdt)
        a, b = he.to_bytes(), hq.to_bytes()
        assert a[:8] + a[9:] == b[:8] + b[9:]  # identical except the shape code (byte 8)
        assert np.array_equal(he._stored, hq._stored)


def test_zero_residual_float64_identity():
    dom, v, inp = _inputs(np.random.default_rng(2).gamma(0.5, size=4000), 50)
    for atoms in (True, False):
        p = zero_residual_encoder(64, atoms).encode_buckets(inp)
        assert np.array_equal(p, inp.quantile_knots())


def test_residual_head_always_valid():
    rng = np.random.default_rng(3)
    base = make_valid(np.sort(rng.uniform(size=(2000, 4)), axis=1)[:, [0, 1, 2, 3]])
    out = rng.normal(0, 30, size=(2000, 4))
    check_valid(residual_head(base, out), "float64")
    assert np.array_equal(residual_head(base, np.zeros_like(out)), base)


def test_routed_extremes():
    col = np.concatenate([np.random.default_rng(4).normal(size=3000), np.full(500, 0.0)])
    dom, v, inp = _inputs(col, 20)
    inner = uniform_encoder(32)
    all_q = RoutedEncoder(inner, n_min=0.0).encode_buckets(inp)
    assert np.array_equal(all_q, inp.quantile_knots())
    none = RoutedEncoder(inner).encode_buckets(inp)
    assert np.array_equal(none, inner.encode_buckets(inp))
    assert np.array_equal(RoutedEncoder(inner, tau_j=0.0, m_min=1).encode_buckets(inp), inp.quantile_knots())
    r = RoutedEncoder(inner, tau_j=0.1)
    m = r.route_mask(inp)
    assert m.any() and not m.all()
    p = r.encode_buckets(inp)
    assert np.array_equal(p[m], inp.quantile_knots()[m])
    assert np.array_equal(p[~m], inner.encode_buckets(inp)[~m])


def test_routed_manifest_roundtrip():
    zr = zero_residual_encoder(32, True)
    weights = {f"W{i}": w for i, w in enumerate(zr.W)} | {f"b{i}": b for i, b in enumerate(zr.b)}
    man = {"name": "r", "encoder_type": "routed", "routing": {"tau_j": 0.2, "m_min": 3, "u_min": None, "n_min": 1e5},
           "inner": zr.manifest}
    enc = encoder_from_manifest(weights, man)
    assert isinstance(enc, RoutedEncoder) and isinstance(enc.inner, ResidualEncoder)
    assert enc.tau_j == 0.2 and enc.u_min is None and enc.n_min == 1e5 and enc.m_min == 3


def test_precomputed_inputs_match():
    dom, v, inp = _inputs(np.random.default_rng(6).exponential(size=6000), 30)
    J, u = inp.atom_stats()
    pre = PrecomputedInputs(inp.ecdf(FINE_GRID), inp.n_eff, inp.quantile_knots(), J, u, inp.n)
    enc = zero_residual_encoder(128, True)
    assert np.array_equal(enc.features(pre), enc.features(inp))
    sub = np.arange(len(inp)) % 3 == 0
    assert np.array_equal(pre.subset(sub).ecdf(enc.grid), inp.subset(sub).ecdf(enc.grid))
    assert np.array_equal(pre.subset(sub).quantile_knots(), inp.subset(sub).quantile_knots())


def test_residual_feature_layout():
    assert n_residual_features(32, True) == 32 + 2 + 5 + 3
    assert residual_feature_spec(32, False)["n_features"] == 39


def test_build_profile_phases():
    prof = {}
    EquiWidthHistogram.build(np.random.default_rng(7).normal(size=10000), 64, shape="aegram",
                             encoder=RoutedEncoder(zero_residual_encoder(32, True), tau_j=0.1), profile=prof)
    for key in ("sort", "bucketize", "quantiles", "atoms", "ecdf", "encode", "store"):
        assert key in prof and prof[key] >= 0.0


def test_quantile_close_to_grid_version():
    from aegram import fitting

    dom, v, inp = _inputs(np.random.default_rng(8).normal(size=20000), 16)
    g = fitting.quantile_params(inp.ecdf(fitting.FIT_GRID))
    assert np.max(np.abs(g - inp.quantile_knots())) <= 1.0 / 1024 + 1e-9
    assert MIN_KNOT_GAP > 0
