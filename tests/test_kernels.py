import numpy as np
import pytest

from aegram import EquiDepthHistogram, EquiWidthHistogram
from aegram.eval import make_workload
from aegram.kernels import HAVE_NUMBA, FastEstimator

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")


def columns():
    rng = np.random.default_rng(0)
    return [
        ("float", rng.lognormal(0, 1.5, 20_000)),
        ("int64", rng.integers(-(2**62), 2**62, 20_000)),
        ("int64_small", rng.zipf(1.7, 20_000).astype(np.int64)),
        ("uint64", rng.integers(2**63, 2**64 - 1, 20_000, dtype=np.uint64, endpoint=True)),
    ]


@pytest.mark.parametrize("name,v", columns())
@pytest.mark.parametrize("method", ["ew-none", "ew-quantile-u8", "ew-quantile-f16", "ed"])
def test_numba_matches_numpy(name, v, method):
    if method == "ed":
        h = EquiDepthHistogram.build(v, 64)
    else:
        shape = "none" if method == "ew-none" else "quantile"
        dt = "uint8" if method.endswith("u8") else "float16"
        h = EquiWidthHistogram.build(v, 64, shape=shape, param_dtype=dt)
    rng = np.random.default_rng(1)
    w = make_workload(np.sort(v), h.kind, 3000, rng)
    fe = FastEstimator(h)
    for li in (True, False):
        for hi in (True, False):
            a = h.estimate_batch(w["lo"], w["hi"], li, hi)
            b = fe.estimate_batch(w["lo"], w["hi"], li, hi)
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-7)
