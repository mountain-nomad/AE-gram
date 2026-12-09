import numpy as np
import pytest

from aegram.encoder import head_to_params, uniform_encoder
from aegram.eval.metrics import q_error, surrogate_log_ratio
from aegram.features import K, N_FEATURES
from aegram.spline import (
    MIN_KNOT_GAP, MIN_X_GAP, UNIFORM_PARAMS, check_valid, dequantize, pl_cdf, pl_cdf_sum_form, quantize,
)

DTYPES = ["float32", "float16", "uint8"]


def random_params(n, rng):
    """Valid float64 knots via the encoder head (covers the whole valid set)."""
    return head_to_params(rng.normal(0, 3, size=(n, 6)))


def adversarial_params():
    d = MIN_KNOT_GAP
    rows = [
        [d, 0.0, 2 * d, 1.0],               # all mass in a minimal segment
        [d, 0.0, 1 - d, 1.0],
        [1 - 2 * d, 0.3, 1 - d, 0.3],       # knots near 1 (largest float16 ulp)
        [0.5, 0.5, 0.5 + d, 0.5],           # minimal middle gap
        [d, 1.0, 2 * d, 1.0],               # flat after a steep start
        [1.5 / 255, 0.2, 2.5 / 255, 0.4],   # exactly at uint8 half-code boundaries
        [0.5 / 255 + d, 0.0, 0.5 / 255 + 2 * d, 0.0],
        [126.5 / 255, 0.1, 127.5 / 255, 0.9],
        [1 / 3, 1 / 3, 2 / 3, 2 / 3],
    ]
    p = np.array(rows, dtype=np.float64)
    # the encoder guarantee is gaps >= d up to float64 rounding
    check_valid(p, "float64")
    return p


def all_test_params(rng, n=1_000_000):
    return np.vstack([random_params(n, rng), adversarial_params()])


def test_uniform_head_and_zero_init_encoder():
    p = head_to_params(np.zeros((3, 6)))
    np.testing.assert_allclose(p, np.tile(UNIFORM_PARAMS, (3, 1)), atol=1e-15)
    enc = uniform_encoder()
    p2 = enc.encode(np.random.default_rng(0).normal(size=(5, N_FEATURES)))
    np.testing.assert_allclose(p2, np.tile(UNIFORM_PARAMS, (5, 1)), atol=1e-15)


def test_head_gaps_respect_minimum():
    rng = np.random.default_rng(1)
    p = head_to_params(rng.normal(0, 50, size=(200_000, 6)))
    check_valid(p, "float64")
    gaps = np.stack([p[:, 0], p[:, 2] - p[:, 0], 1 - p[:, 2]], 1)
    assert gaps.min() >= MIN_KNOT_GAP - 1e-15


@pytest.mark.parametrize("dtype", ["float64"] + DTYPES)
def test_endpoints_exact_and_monotone(dtype):
    rng = np.random.default_rng(2)
    p = np.vstack([random_params(20_000, rng), adversarial_params()])
    if dtype != "float64":
        p = dequantize(quantize(p, dtype), dtype)
    assert np.all(pl_cdf(np.zeros(len(p)), p) == 0.0)
    assert np.all(pl_cdf(np.ones(len(p)), p) == 1.0)
    assert np.all(pl_cdf(np.full(len(p), -0.5), p) == 0.0)
    assert np.all(pl_cdf(np.full(len(p), 1.5), p) == 1.0)
    t = np.linspace(-0.01, 1.01, 2001)
    F = pl_cdf(t[None, :], p[:, None, :])
    assert np.all(np.diff(F, axis=1) >= 0.0)
    assert F.min() >= 0.0 and F.max() <= 1.0
    # knots are interpolated exactly
    np.testing.assert_allclose(pl_cdf(p[:, 0], p), p[:, 1], atol=1e-12)
    np.testing.assert_allclose(pl_cdf(p[:, 2], p), p[:, 3], atol=1e-12)


def test_query_form_matches_training_form():
    rng = np.random.default_rng(3)
    p = np.vstack([random_params(20_000, rng), adversarial_params()])
    t = rng.uniform(0, 1, size=(len(p), 64))
    np.testing.assert_allclose(pl_cdf(t, p[:, None, :]), pl_cdf_sum_form(t, p[:, None, :]), atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_quantization_preserves_strict_order(dtype):
    rng = np.random.default_rng(4)
    p = all_test_params(rng)
    stored = quantize(p, dtype)
    check_valid(stored, dtype)  # the loader's check
    d = dequantize(stored, dtype)
    gaps = np.stack([d[:, 0], d[:, 2] - d[:, 0], 1 - d[:, 2]], 1)
    assert np.all(gaps > 0), "x knots must stay strictly ordered"
    assert np.all(d[:, 3] >= d[:, 1]) and d[:, 1].min() >= 0 and d[:, 3].max() <= 1
    assert np.all(pl_cdf(np.ones(len(d)), d) == 1.0)
    if dtype == "uint8":
        # uint8 guarantee is exact on integer codes: every gap >= 1 code
        q = stored.astype(int)
        code_gaps = np.stack([q[:, 0], q[:, 2] - q[:, 0], 255 - q[:, 2]], 1)
        assert code_gaps.min() >= 1
        assert gaps.min() >= 1 / 255 - 1e-15  # float view of the same codes
    else:
        assert gaps.min() >= MIN_X_GAP[dtype]
    # quantization error is bounded
    err = np.abs(d - p).max()
    assert err <= {"float32": 1e-7, "float16": 3e-4, "uint8": 1 / 255}[dtype]


def test_uint8_half_codes_and_clamp():
    # knots exactly at half codes with the minimum gap: in exact arithmetic
    # round-half-up gives consecutive codes; in floating point the product can
    # land one ulp below the half, which the deterministic clamp repairs.
    x1 = (np.arange(1, 253) + 0.5) / 255.0
    x2 = x1 + 1.0 / 255.0
    p = np.stack([x1, np.full_like(x1, 0.2), x2, np.full_like(x1, 0.6)], 1)
    p = p[(1.0 - p[:, 2]) >= MIN_KNOT_GAP - 1e-15]
    q = quantize(p, "uint8").astype(int)
    assert np.all(q[:, 2] > q[:, 0]) and np.all(q[:, 0] >= 1) and np.all(q[:, 2] <= 254)
    raw = np.floor(255.0 * p + 0.5).astype(int)
    assert np.abs(q - raw).max() <= 1  # the clamp moves a code by at most one
    # NumPy's half-to-even rint would round 2.5 down to 2: not what we use
    assert np.rint(2.5) == 2.0 and np.floor(2.5 + 0.5) == 3.0


@pytest.mark.parametrize("bad", [
    [0.0, 0.1, 0.5, 0.6],            # x1 = 0
    [0.5, 0.1, 0.5, 0.6],            # x1 == x2
    [0.3, 0.1, 1.0, 0.6],            # x2 == 1
    [0.3, 0.7, 0.6, 0.6],            # y1 > y2
    [0.3, -0.1, 0.6, 0.6],           # y1 < 0
    [0.3, 0.1, 0.6, 1.1],            # y2 > 1
    [0.3, np.nan, 0.6, 0.6],
    [0.3, 0.1, 0.3 + MIN_KNOT_GAP / 2, 0.6],  # gap below the minimum
])
def test_validation_rejects(bad):
    with pytest.raises(ValueError):
        check_valid(np.array([bad]), "float32")


def test_validation_rejects_bad_uint8_codes():
    for codes in ([0, 10, 20, 30], [5, 10, 5, 30], [5, 10, 255, 30], [5, 40, 9, 30]):
        with pytest.raises(ValueError):
            check_valid(np.array([codes], dtype=np.uint8), "uint8")


def test_surrogate_within_log2_of_qerror():
    rng = np.random.default_rng(5)
    e = np.concatenate([np.zeros(100), rng.uniform(0, 2, 10_000), 10 ** rng.uniform(-3, 7, 100_000)])
    t = np.concatenate([rng.uniform(0, 5, 100), rng.permutation(np.concatenate([np.zeros(500), 10 ** rng.uniform(-3, 7, 109_500)]))])
    s = surrogate_log_ratio(e, t)
    lq = np.log(q_error(e, t))
    assert np.all(np.abs(np.abs(s) - lq) <= np.log(2) + 1e-12)


def test_feature_count():
    assert N_FEATURES == K + 2


def test_make_valid_symmetric_separation_and_idempotence():
    from aegram.spline import MIN_KNOT_GAP as D, make_valid

    p = make_valid(np.array([[0.5, 1 / 3, 0.5, 2 / 3]]))
    np.testing.assert_allclose(p[0, [0, 2]], [0.5 - D / 2, 0.5 + D / 2], rtol=0, atol=1e-15)
    edge = make_valid(np.array([[0.0, 0.2, 0.0, 0.4], [1.0, 0.2, 1.0, 0.9]]))
    check_valid(edge, "float64")
    rng = np.random.default_rng(0)
    raw = rng.uniform(-0.2, 1.2, (100000, 4))
    raw[::3, 2] = raw[::3, 0] + rng.uniform(0, 2 * D, len(raw[::3]))
    once = make_valid(raw)
    check_valid(once, "float64")
    assert np.array_equal(make_valid(once), once)
