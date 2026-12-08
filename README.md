# AE-gram

AE-gram extends the classical **equi-width histogram** for 1D range-selectivity
estimation. The bucket boundaries, counts, lookup and lifecycle are those of
equi-width.

The extension is four interpretable numbers per non-empty bucket: two knots
`[x1, y1, x2, y2]` of a monotone 3-segment piecewise-linear CDF inside the
bucket. Fixed end points `(0,0)` and `(1,1)` complete the curve.

* **Build:** a frozen, shared, pretrained encoder computes the knots in one
  batched NumPy pass. There is no per-bucket optimization or training.
* **Query:** a fixed mathematical decoder (`pl_cdf`). No neural network runs
  at query time.

The released encoder (`aegram-v1`) is a **quantile-residual** encoder:
1. It starts from the exact sample quantile knots `q = (q(1/3), 1/3), (q(2/3), 2/3)`.
2. It outputs constrained corrections `knots = make_valid(q + tanh(MLP(features)))`.

With a zero network it reproduces the quantile spline bit for bit.

## Install

Inference needs only NumPy. Torch is used for training only.

```
pip install /path/to/AE-gram            # or: pip install "git+file:///path/to/AE-gram@weights-v1"
pip install "/path/to/AE-gram[fast]"    # optional Numba kernels (FastEstimator)
```

To verify an install (run it with the installed package, not the source tree):

```
python -I /path/to/AE-gram/scripts/handoff_check.py
```

The script checks a fixture generated in the development environment:
* model loading and sha256 checks;
* the low-level pipeline gives the same result as `build`;
* every precision, and serialization round-trips;
* int64/uint64 columns;
* that torch is absent;
* the Numba kernels, if numba is installed.

It prints `HANDOFF CHECK: PASS`.

## Bundled frozen models (tag `weights-v1`)

| name | what | use |
|---|---|---|
| `aegram-v1` (default) | quantile-residual encoder, K = 32, atom features, no routing | primary |
| `aegram-v1-routed` | **same weights file**; buckets with an exact atom (J >= 0.5, at least 2 equal values) keep the quantile knots | more conservative alternative |
| `aegram-exp-free-k128` | earlier free encoder (softmax-gap head, K = 128) | experimental ablation baseline only |

```python
import aegram
aegram.available_models()                    # ['aegram-exp-free-k128', 'aegram-v1', 'aegram-v1-routed']
aegram.model_manifest("aegram-v1")["scope"]   # provenance, metrics, training objective, scope
```

Each `.json` manifest records:
* the encoder type, feature specification and architecture;
* the minimum knot gap and the sha256 of the weights (checked on load);
* the training configuration and seed, and the git commit;
* validation metrics re-measured from the exported weights;
* the test summary.

## Quick start

```python
import numpy as np
from aegram import EquiWidthHistogram, load_encoder

enc = load_encoder()                                   # "aegram-v1"
h = EquiWidthHistogram.build(sample, n_buckets=64, table_rows=N, encoder=enc,
                             param_dtype="float32")    # or "float16" / "uint8"
h.estimate(10.0, 20.0)                                 # rows with 10 <= x <= 20 (non-null rows only)
h.estimate(None, 20, hi_inclusive=False)               # x < 20 (open lower bound)
est = h.estimate_batch(los, his)                       # vectorized; arrays in the column's dtype
blob = h.to_bytes(); h2 = EquiWidthHistogram.from_bytes(blob)   # no encoder needed to load
h.nbytes                                               # serialized size (equal-memory comparisons)
```

Baselines with the same storage and decoder:
* `shape="none"`: classical equi-width.
* `shape="quantile"`: the exact quantile spline.
* `shape="shrink"`: quantile knots shrunk toward uniform.
* `shape="directfit"`: per-bucket optimization of the knots. It is slow and
  is a baseline only.

`aegram.EquiDepthHistogram` is an external baseline. `aegram.budget.max_buckets_for_budget`
finds the bucket count that fits a byte budget, measured from real
serialized sizes.

**Build arguments**
* `table_rows` = N, including NULLs. Estimates count non-null rows only.
* `null_count` = NULL rows of the sample that are not passed in `values`.
* `sample_fraction`: defaults to sample rows / N. It sets the effective sample
  size `n_eff = n / (1 - f)` fed to the encoder; f = 1 means full data.
* `shape_values` / `count_values`: optional full-data shapes or counts inside
  the sample's boundaries.
* `profile={}`: returns per-phase build times (sort, bucketize, ecdf,
  quantiles, atoms, encode, store).

## Semantics

* **Float columns:** continuous semantics, so inclusive and exclusive bounds
  give the same estimate. NaN is NULL; +/-inf raises.
* **Integer columns** (int64, uint64, bool, datetime64 as int64): value `v`
  owns `[v, v + 1)` and bounds are exact, including uint64 keys near 2^64.
  No value is ever cast to float before bucketing.
* **Constant column:** one non-null value is a point mass (no buckets).
* **Empty input:** always estimates 0.

## Precision and storage

* Knots are stored as `float32`, `float16` or `uint8`.
* x stays strictly ordered at every precision. Minimum segment width:
  1/255 for uint8, `1/255 - 2^-11` for float16, `1/255 - 2^-23` for float32.
* The loader validates stored knots and never repairs them.
* `uint8` is the memory-efficient candidate: 4 shape bytes per non-empty
  bucket, vs 8 for float16 and 16 for float32.
  On the synthetic test set, `aegram-v1` scores gm_p95 6.65 with uint8 vs
  6.51 with float32.
* Layout:
  * serialized: 53-byte header + B float32 counts + 4 knots per non-empty
    bucket;
  * in memory: an O(1) slot index (not serialized).

The exact formats are in [docs/FORMAT.md](docs/FORMAT.md).

## Lower-level API (same code as `build`)

```python
from aegram import BucketInputs, load_encoder, quantize, dequantize, check_valid, pl_cdf
from aegram.domain import FloatDomain            # IntDomain(lo, hi, B, "int64" | "uint64") for integers

v = np.sort(sample)                                # non-null values, native dtype
dom = FloatDomain(v[0], v[-1], 64)
pos, starts, ends = dom.bucket_ranges(v)
buckets = np.flatnonzero(ends > starts)
inp = BucketInputs(dom, v, pos, starts, ends, buckets, n_eff=...)   # preprocessing (closed form)
inp.ecdf(grid); inp.quantile_knots(); inp.atom_stats()               # ECDF, exact quantile knots, (J, u)

knots = load_encoder("aegram-v1").encode_buckets(inp)  # [n_buckets, 4] float64, valid
stored = quantize(knots, "uint8"); check_valid(stored, "uint8")
F = pl_cdf(t, dequantize(stored, "uint8")[:, None, :])   # decoder: CDF at normalized positions t in [0, 1]
```

`PrecomputedInputs` offers the same interface over stored arrays (ECDF on
`features.FINE_GRID`, `n_eff`, quantile knots, `J`, `u`, `n`).
`aegram.eval` provides exact ground truth (`ExactColumn`), workloads
(`make_workload`) and `q_error`.

## Scope of the evidence

* All training and evaluation data are **synthetic**.
* The reported test set uses the same 14 distribution families as training,
  with unseen seeds and samples. It demonstrates **in-distribution
  generalization only**, not generalization to unseen families or to
  real-world data.
* Known limits:
  * three segments per bucket;
  * a steep segment of at least 1/255 of the bucket width in place of a true
    point mass;
  * integer-like columns gain little over classical equi-width.

Results, protocol and caveats are in [docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

* `src/aegram/`: the package (NumPy only; Numba optional); `weights/` holds the frozen models.
* `training/`: corpus generation, torch twin of the encoder, losses,
  training, export (`python -m training.release_v1`).
* `experiments/`: validation and test comparisons, routing tuning, build-time benchmark.
* `results/`: all experiment outputs, run index (`results/RUNS.md`),
  pre-registered test protocol (`results/test_v1_preregistration.md`).
* `runs/`: every training run (config, result, checkpoint).
* `tests/`: `pytest`. `scripts/handoff_check.py` checks a clean, torch-free
  install against reference outputs.
