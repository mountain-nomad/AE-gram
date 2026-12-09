# AE-gram results

> **Scope of the evidence.** Everything below is on synthetic data. The test
> set uses the same 14 distribution families as training and validation, with
> unseen seeds, columns, samples and workloads. It therefore demonstrates
> **in-distribution generalization only**. It does not show generalization to
> unseen distribution families or to real-world datasets. Those are evaluated
> separately: real data in the evaluation repository, held-out families still
> pending here.

## Frozen release v1 (tag `weights-v1`)

| bundled model | weights | configuration | status |
|---|---|---|---|
| `aegram-v1` (default of `load_encoder()`) | `aegram-v1.npz` = runs/qresR_K32_a1_r0.03 | quantile-residual, no routing | primary |
| `aegram-v1-routed` | the same `aegram-v1.npz` (`weights_file` in the manifest) | atom routing tau_j = 0.5, m_min = 2 | alternative configuration |
| `aegram-exp-free-k128` | `aegram-exp-free-k128.npz` = runs/res_K128_M513 | free encoder, no routing | experimental ablation baseline |

* Knot storage: float32, float16 and uint8 are all supported. uint8 is the
  memory-efficient candidate: on test v1, aegram-v1 scores 6.65 with uint8
  vs 6.51 with float32. It stores 4 shape bytes per non-empty bucket, vs 8 for
  float16 and 16 for float32.
* Selection used validation only. No architecture or hyperparameter was
  changed after the test results.
* Export: `python -m training.release_v1`. Each manifest records validation
  metrics re-measured from the exported weights, the test summary, scope,
  training objective and provenance.

## Options 2 and 3: quantile-residual encoder and rule-based routing

All numbers are on synthetic data. Metric: gm_p95 = geometric mean over
histograms of the per-histogram 95th-percentile q-error (q = max(e,t)/min(e,t),
counts clamped at 1 row). Lower is better.

### Protocol

* **Validation set v3** (model selection, kappa, routing rules): 168
  histograms, 14 families, seeds 0 and 1, N = 200k, f in {0.003, 0.03, 1},
  B in {32, 128}, 1000 queries per column.
* **Test set v1** (`experiments/compare_test.py`): 504 histograms, 14 families,
  seeds 10 and 11, another base seed, f in {0.001, 0.003, 0.01, 0.03, 0.1, 1},
  B in {16, 64, 256}. It was never used for training, selection or tuning.
  The protocol was written before any test result was viewed
  (`results/test_v1_preregistration.md`).
* **Shared conditions:** every method builds from the same sample with the same
  boundaries and counts. Every shape method stores 4 knots per non-empty bucket
  and uses the same bytes at the same B.
* **Families:** in-distribution for every model (no family is held out). The
  leave-family-out evaluation is still pending.

### Changes made while doing this (all affect the baselines, too)

1. **Exact quantile knots** (`aegram.inputs`).
   * Float columns: type-1 sample quantiles.
   * Integer columns: exact inversion of the unit-spread ECDF.
   * These replace the earlier ECDF-grid inversion. The grid version was off by
     less than 1/1024.
2. **Symmetric `make_valid`.** When both knots fall on one atom, the steep
   segment is now *centered* on it. Before, it *started* at the atom, so
   F(atom) = 1/3 for inclusive bounds on the atom value.
   * Quantile spline on validation: 3.49 -> 3.27.
   * Atomic group: 19.8 -> 14.6.
   * Smooth and integer-like groups: unchanged.
   * Directfit and the residual head use the same projection.
3. **Faster atom statistics.** Now 1-6 ms per 1M sorted values (previously
   about 70 ms on columns without ties).
4. **Training objective: data-anchored ranges.** Grid-only targets never
   coincide with atoms, while queries with data-valued bounds evaluate exactly
   there. Each training bucket therefore gets 16 population values drawn
   uniformly over rows, each with its exclusive and inclusive true shares.
   These feed inclusive one-sided ranges, all pairs, and an L1 term
   (`training/losses.py::anchor_loss`, corpus v4).
   * Without anchors, the residual encoder destroyed atoms. On validation,
     zipf_int went 18.9 -> 2456.
   * Model class, storage and decoder are unchanged.

### Validation (selection)

Residual = `qresR_*`: K = 32, atom features, rho = correction penalty,
gamma = 10, anchored loss. Each run was selected behind the router
(tau_j = 0.5, m_min = 2).

| model | routed | unrouted | smooth | atomic | intlike |
|---|---|---|---|---|---|
| quantile (exact) | - | 3.270 | 2.070 | 14.56 | 2.487 |
| directfit (sample) | - | 3.430 | 2.250 | 11.38 | 3.181 |
| free K128 (existing) | 3.132 | 3.898 | 1.933 | 42.2 / 15.1 routed | 2.337 |
| residual, rho = 0.03, seed 0 (**selected**) | 3.069 | **2.841** | 1.966 | 9.16 | 2.354 |
| residual, rho = 0.03, seed 1 | 3.081 | 2.933 | 1.957 | 10.74 | 2.356 |
| residual, rho = 0.03, seed 2 | 3.172 | 3.667 | 1.982 | 29.18 | 2.376 |
| residual, rho = 0.1 | 3.170 | 2.999 | 2.001 | 11.08 | 2.386 |
| residual, rho = 0 | 3.167 | 3.977 | 1.969 | 43.6 | 2.364 |
| residual, no atom features | 3.150 | 3.861 | 1.990 | 37.0 | 2.364 |
| residual K128 | 3.178 | 3.574 | 2.010 | 24.6 | 2.415 |

The smooth/atomic/intlike columns are unrouted unless marked "routed".

* For the selected residual encoder, routing re-tuned on validation (550
  rules) chooses "no routing".
* For the free K128 encoder, the tuned rule is tau_j = 0.5, m_min = 2.

### Test set (504 histograms)

| method | all | smooth | atomic | intlike | f=0.001 | f=0.01 | f=1 |
|---|---|---|---|---|---|---|---|
| EW, same B | 14.88 | 4.68 | 1533 | 3.17 | 21.5 | 11.8 | 15.7 |
| EW, equal bytes (float32) | 13.75 | 4.78 | 767 | 4.14 | 36.8 | 9.9 | 10.8 |
| quantile (exact) | 7.49 | 3.37 | 142 | 3.32 | 15.2 | 6.43 | 6.70 |
| shrink, kappa = 0.1 | 7.54 | 3.36 | 149 | 3.30 | 15.5 | 6.45 | 6.70 |
| directfit, sample | 9.01 | 4.02 | 152 | 4.59 | 38.3 | 6.69 | 5.57 |
| directfit, full data (reference) | 6.93 | 2.85 | 171 | 2.99 | 13.5 | 6.25 | 5.57 |
| free K128 (existing) | 7.73 | 3.02 | 232 | 3.15 | 15.7 | 7.05 | 6.76 |
| **Option 3**: routed free K128 | 6.94 | 3.02 | 140 | 3.15 | 14.0 | 6.08 | 6.13 |
| **Option 2**: residual (selected) | **6.51** | **2.98** | **108** | 3.16 | 13.7 | **5.69** | 5.60 |
| residual + routing tau_j = 0.5 | 6.74 | 2.98 | 127 | 3.16 | 13.6 | 5.94 | 5.81 |
| residual, seed 1 / seed 2 | 6.67 / 7.52 | 3.02 / 3.03 | 117 / 201 | 3.16 / 3.20 | | | |
| routed residual, seed 1 / seed 2 | 6.85 / 7.11 | | 132 / 155 | | | | |
| residual, uint8 | 6.65 | 2.97 | 120 | 3.16 | 13.7 | 5.72 | 5.93 |
| EW, equal bytes (uint8) | 14.18 | 4.53 | 1167 | 3.61 | 25.5 | 10.9 | 13.4 |

Paired comparisons (ratio of gm_p95, bootstrap 95% CI, column-level Wilcoxon
over 28 columns):

| comparison | ratio | CI | columns won | p |
|---|---|---|---|---|
| residual vs quantile | 0.870 | [0.845, 0.894] | 26 of 28 | 7e-6 |
| residual vs routed free K128 | 0.939 | | 21 of 28 | 0.004 |
| residual vs EW at equal bytes | 0.47 | | 27 of 28 | |
| uint8 vs float32 knots, residual | 1.022 | [0.998, 1.056] | | |

The uint8 comparison is not significant, and uint8 halves the shape bytes.

Build cost, single thread, N = 1M, median of repeats
(`results/build_time.json`):

| method | shape-specific phases (ECDF, quantiles, atoms, encoder) |
|---|---|
| quantile | 0.4-2 ms |
| residual / free / routed encoders | 2-17 ms (largest at B = 256) |
| directfit | 1.5-15 s |

At f = 1 the sort and bucketize phases (100-300 ms) dominate every method.
They are also noisy across runs.

### Training objectives: DirectFit vs the residual encoder

The two methods optimize different objectives, so the DirectFit rows are a
baseline for "per-bucket optimization of the grid objective", not an upper
bound for the encoder.

| | DirectFit (`aegram.fitting.directfit_params`) | residual encoder `aegram-v1` (`training/train.py`) |
|---|---|---|
| what is optimized | the 4 knots of each bucket, separately, at build time | shared network weights, offline, over 100k synthetic buckets |
| target | the ECDF of the bucket's input data (sample, or full data for `directfit_full`) | the *population* CDF of the bucket, while seeing only the sample ECDF (denoising) |
| CDF term | L1 on the 129-point grid | L1 on the 129-point grid + L1 at 16 data anchors |
| range term | 0.3 * Huber log-ratio surrogate on deterministic grid ranges | 0.3 * Huber log-ratio surrogate on random grid ranges + inclusive one-sided and pairwise ranges between data anchors (anchor weight 1) |
| atoms | invisible to the objective: grid points rarely coincide with atoms | anchors carry the exclusive/inclusive shares at atom values |
| regularization | none | 0.03 * L1 size of corrections to the quantile knots; x-moves cost 1 + 10 J |
| start point / search | grid search over knot pairs + closed-form y + pattern search | exact quantile knots + tanh-bounded correction |
| model selection | none (fixed lambda = 0.3) | epoch chosen on validation end-to-end q-error (gm_p95, behind the router) |

Consequences seen in the results:
* DirectFit on the sample overfits small samples (f = 0.001: 38.3 vs 13.7).
* DirectFit on full data is the best method on smooth and integer-like
  families. It is worse than the residual encoder on atomic families (171 vs
  108), because its objective does not see atoms.
* An anchored DirectFit was not evaluated.

### Caveats

* **Seed sensitivity.** Seed 2 of the selected configuration is no better than
  quantile on test, because of atomic families. Validation ranked the seeds the
  same way as test.
* **Routing as a safety net.** It reduces the spread across seeds (test
  6.74-7.11 routed vs 6.51-7.52 unrouted) at a cost for the best seed.
* **Integer-like columns.** Classical EW at the same B is as good as any shape
  method (3.17 vs 3.16).
* **Atomic p99.** It stays very high for every method (about 1200-1600). This
  is the representation limit: 3 segments, minimum segment width 1/255.
* **Directfit objective.** Directfit uses the grid-only objective. An anchored
  objective would likely make it stronger on atoms.
