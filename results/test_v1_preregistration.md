# Test set v1: pre-registered protocol (written before any test result was viewed)

Test set: `experiments/compare_test.py` (14 families x seeds 10, 11; N = 200k;
f in {0.001, 0.003, 0.01, 0.03, 0.1, 1}; B in {16, 64, 256}; 1000 queries per
column; base seed 2026, disjoint from validation base seed 777). One sample
per (column, f) shared by all methods and all B. Every method is a real
`EquiWidthHistogram.build` from that sample.

Nothing below is tuned on the test set. All choices come from validation set v3
(168 histograms, seeds 0, 1, base seed 777):

| method | choice made on validation |
|---|---|
| `quantile` | exact sample quantile knots, symmetric `make_valid` |
| `shrink:0.1` | best kappa > 0 on validation (kappa -> 0 is `quantile` itself) |
| `directfit`, `directfit_full` | fixed hybrid objective, lambda = 0.3 |
| `enc:free128` | existing free encoder runs/res_K128_M513 (experimental baseline) |
| `routed:free128` | Option 3: rule tuned on validation for this inner encoder (results/routing_res_K128_M513.json): tau_j = 0.5, m_min = 2 |
| `enc:qres` | Option 2 alone: the quantile-residual run with the best validation gm_p95 among the qresR_* runs (selected behind the router) |
| `routed:qres` | Option 2 + 3: same run, routing rule re-tuned on validation with the same grid |
| `ew`, `ew_bytes` | classical equi-width at the same B and at equal serialized bytes |
| `@u8` | uint8 knots for quantile and the two routed finalists; `ew_bytes@u8` matches uint8 bytes |

Primary metric: geometric mean over histograms of per-histogram p95 q-error
(gm_p95). Reported breakdowns: overall; family group (smooth / atomic /
integer-like); family; f; B; group x f; p50 / p99. Paired comparisons:
bootstrap 95% CI of the gm ratio and Wilcoxon signed-rank p over histograms.
A difference is called significant only if p < 0.01 and the CI excludes 1.
Histograms are not independent within a column (same column, 18 configs), so
the column-level (28 columns) paired test is also reported.

## Addendum (validation outcome, still before viewing any test result)

* Selected quantile-residual run (best routed validation gm_p95 among qresR_*):
  `runs/qresR_K32_a1_r0.03` (K = 32, atom features, rho = 0.03, gamma = 10,
  anchored loss mu = 1; validation routed 3.069, unrouted 2.841).
* Routing re-tuned on validation for this model (550 rules): best rule = no
  routing (2.841), so `routed:qres` (tuned) is identical to `enc:qres`.
* Added, as clearly labeled extra rows (not selected on test):
  `routed:qres` with the fixed rule tau_j = 0.5, m_min = 2 (safety net,
  validation 3.069), and seeds 1 and 2 of the same configuration, unrouted
  and routed, to report seed sensitivity (validation unrouted 2.933 / 3.667,
  routed 3.081 / 3.172).
