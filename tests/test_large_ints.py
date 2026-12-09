"""int64 / uint64 domains: exact bucketing, lookup and ground truth beyond 2**53."""

import bisect
import warnings

import numpy as np
import pytest

from aegram import EquiDepthHistogram, EquiWidthHistogram
from aegram.eval import ExactColumn, make_workload

U64MAX = 2**64 - 1
I64MIN, I64MAX = -(2**63), 2**63 - 1


def cases():
    rng = np.random.default_rng(0)
    out = []
    # uint64 keys near the top of the range (span > 2**53)
    hi = np.uint64(U64MAX)
    v = hi - rng.integers(0, 2**60, 5000, dtype=np.uint64)
    out.append(("u64_top", np.concatenate([v, [hi]])))
    # full 2**64 span
    v = rng.integers(0, 2**64 - 1, 5000, dtype=np.uint64, endpoint=True)
    out.append(("u64_full", np.concatenate([v, np.array([0, U64MAX], dtype=np.uint64)])))
    # int64 extremes
    v = rng.integers(I64MIN, I64MAX, 5000, dtype=np.int64, endpoint=True)
    out.append(("i64_full", np.concatenate([v, np.array([I64MIN, I64MAX], dtype=np.int64)])))
    # dense keys just above 2**53 (float64 cannot tell neighbours apart)
    base = np.uint64(2**53 + 1)
    v = base + rng.integers(0, 3000, 8000, dtype=np.uint64)
    out.append(("u64_dense_2p53", v))
    return out


@pytest.mark.parametrize("name,v", cases())
def test_bucket_assignment_matches_python_ints(name, v):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no overflow / promotion warnings
        h = EquiWidthHistogram.build(v, 37)
    lo, hi = min(int(x) for x in v), max(int(x) for x in v)
    span = hi - lo + 1
    B = min(37, span)
    edges = [(i * span) // B for i in range(B)]
    expect = np.zeros(B)
    for x in v:
        expect[bisect.bisect_right(edges, int(x) - lo) - 1] += 1
    np.testing.assert_array_equal(h.counts.astype(np.float64), expect)
    assert h.estimate() == pytest.approx(len(v))


@pytest.mark.parametrize("name,v", cases())
def test_bucket_aligned_queries_exact(name, v):
    h = EquiWidthHistogram.build(v, 37)
    dom = h.domain
    lo = dom.lo
    ex = ExactColumn(v)
    srt = sorted(int(x) for x in v)
    for k in range(1, dom.B):
        upper = lo + int(dom.edges[k]) - 1  # last integer of bucket k-1
        est = h.estimate(None, upper)
        exact = bisect.bisect_right(srt, upper)
        assert est == pytest.approx(exact, rel=1e-6, abs=1e-6), (name, k)
        est_ex = h.estimate(None, upper + 1, hi_inclusive=False)
        assert est_ex == pytest.approx(exact, rel=1e-6, abs=1e-6)
    # truth vs python brute force on random workloads
    rng = np.random.default_rng(1)
    w = make_workload(ex.sorted, ex.kind, 300, rng)
    tru = ex.count_batch(w["lo"], w["hi"])
    for i in range(300):
        a, b = int(w["lo"][i]), int(w["hi"][i])
        assert tru[i] == bisect.bisect_right(srt, b) - bisect.bisect_left(srt, a)
        assert a <= b


@pytest.mark.parametrize("name,v", cases())
def test_roundtrip_and_equidepth(name, v):
    for shape in ("none", "quantile"):
        h = EquiWidthHistogram.build(v, 37, shape=shape, param_dtype="uint8")
        h2 = EquiWidthHistogram.from_bytes(h.to_bytes())
        rng = np.random.default_rng(2)
        w = make_workload(np.sort(v), h.kind, 200, rng)
        np.testing.assert_array_equal(h.estimate_batch(w["lo"], w["hi"]), h2.estimate_batch(w["lo"], w["hi"]))
    ed = EquiDepthHistogram.build(v, 20)
    assert ed.estimate() == pytest.approx(len(v))
    ed2 = EquiDepthHistogram.from_bytes(ed.to_bytes())
    assert ed2.estimate(None, int(np.sort(v)[len(v) // 2])) == pytest.approx(
        ed.estimate(None, int(np.sort(v)[len(v) // 2])))
