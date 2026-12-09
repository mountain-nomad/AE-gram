# Training runs (all preserved in runs/<name>/: config.json, result.json, best.pt)

Every run is CPU-only, with 100k training buckets, hidden [128, 128],
lambda = 0.3, lr 0.002, batch 512, up to 40 epochs and patience 8 on the
validation end-to-end metric. Exceptions: `smoke` (10k buckets, hidden
[64, 64], 3 epochs) and the diagnostics `qres_diag*` (3-4 epochs). The seed is the torch/numpy seed of the run. The
corpus seed is 1 for training shards and 2 for the bucket-level validation
shards. The full configuration is in each `config.json`.

"val gm_p95" is the selection metric the run used:
* without `select_routing`: unrouted validation gm_p95;
* with it: validation gm_p95 behind that router.

The validation set is valset_v2 for the `res_*`, `c100k*` and `smoke` runs,
and valset_v3 for all others. Free encoders do not use quantile knots, so v2
and v3 give them identical numbers.

| run | model | K | M | corpus | anchor_mu | rho | gamma | atoms | seed | n_train | select_routing | best epoch | val gm_p95 (selection metric) | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c100k_lam0.3_h128_s0 | free | 32 | 129 | main | 0 | - | - | - | 0 | 100000 | - | 4 | 4.4496 | complete |
| freeAR_K32 | free | 32 | 129 | main_v4 | 1.0 | - | - | - | 0 | 100000 | tau_j=0.5, m_min=2 | 37 | 3.1384 | complete |
| qresA_K32_a1_r0.03 | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 0 | 100000 | - | 0 | 3.2698 | complete |
| qresA_K32_a1_r0.1 | qres | 32 | 129 | main_v4 | 1.0 | 0.1 | 10.0 | True | 0 | 100000 | - | 0 | 3.2698 | complete |
| qresA_K32_a1_r0 | qres | 32 | 129 | main_v4 | 1.0 | 0.0 | 10.0 | True | 0 | 100000 | - | 0 | 3.2698 | complete |
| qresR_K128_a1_r0.03 | qres | 128 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 0 | 100000 | tau_j=0.5, m_min=2 | 8 | 3.1776 | complete |
| qresR_K32_a0_r0.03 | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | False | 0 | 100000 | tau_j=0.5, m_min=2 | 15 | 3.1495 | complete |
| qresR_K32_a1_r0.03 | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 0 | 100000 | tau_j=0.5, m_min=2 | 40 | 3.0687 | complete |
| qresR_K32_a1_r0.03_drop | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 0 | 100000 | tau_j=0.5, m_min=2 | 39 | 3.0982 | complete |
| qresR_K32_a1_r0.03_s1 | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 1 | 100000 | tau_j=0.5, m_min=2 | 39 | 3.0810 | complete |
| qresR_K32_a1_r0.03_s2 | qres | 32 | 129 | main_v4 | 1.0 | 0.03 | 10.0 | True | 2 | 100000 | tau_j=0.5, m_min=2 | 18 | 3.1724 | complete |
| qresR_K32_a1_r0.1 | qres | 32 | 129 | main_v4 | 1.0 | 0.1 | 10.0 | True | 0 | 100000 | tau_j=0.5, m_min=2 | 39 | 3.1695 | complete |
| qresR_K32_a1_r0 | qres | 32 | 129 | main_v4 | 1.0 | 0.0 | 10.0 | True | 0 | 100000 | tau_j=0.5, m_min=2 | 16 | 3.1671 | complete |
| qres_K32_M129_a1_r0.03 | qres | 32 | 129 | main_v3 | 0 | 0.03 | 10.0 | True | 0 | 100000 | - | - | - | interrupted (superseded) |
| qres_diag | qres | 32 | 129 | main_v3 | 0 | 0.0 | 10.0 | True | 0 | 100000 | - | 0 | 3.2698 | complete |
| qres_diag_anc | qres | 32 | 129 | main_v4 | 1.0 | 0.0 | 10.0 | True | 0 | 100000 | - | 0 | 3.2698 | complete |
| res_K128_M513 | free | 128 | 513 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 39 | 3.8979 | complete |
| res_K256_M129 | free | 256 | 129 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 15 | 3.8906 | complete |
| res_K256_M513 | free | 256 | 513 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 7 | 4.1271 | complete |
| res_K32_M129 | free | 32 | 129 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 13 | 4.0843 | complete |
| res_K32_M513 | free | 32 | 513 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 6 | 4.1585 | complete |
| res_K64_M129 | free | 64 | 129 | main_v2 | 0 | - | - | - | 0 | 100000 | - | 11 | 4.1830 | complete |
| smoke | free | 32 | 129 | smoke | 0 | - | - | - | 0 | 10000 | - | 2 | 6.5476 | complete |

Notes
* **Frozen release:** `qresR_K32_a1_r0.03` is `aegram-v1` and
  `aegram-v1-routed` (same weights). `res_K128_M513` is
  `aegram-exp-free-k128`. All three are exported by
  `python -m training.release_v1`.
* **`qresA_*`:** residual encoders selected without routing. Every epoch was
  worse than the epoch-0 quantile spline, so best = epoch 0. They ran on
  corpus v4 before routed selection was introduced.
* **`qres_K32_M129_a1_r0.03`:** interrupted. It used the grid-only objective
  (corpus v3), which was superseded once data anchors were introduced.
* **Diagnostic runs:** `qres_diag` (grid-only objective) and `qres_diag_anc`
  (anchored objective) ran 3-4 epochs with `save_last`. They produced the
  per-family diagnosis behind the anchored loss.
* **Sweep scripts and logs:** `results/sweep_*.sh`, `results/sweep_*_log.txt`,
  `results/logs/<run>.log`.

## Reproducing data and evaluation sets (not committed: about 1.7 GB, deterministic from seeds)

```
python -m training.datagen.corpus --out corpus/main_v4 --n 100000 --seed 1   # v4 = v3 + data anchors (v3/v2 fields identical)
python -m training.datagen.corpus --out corpus/val_v4  --n 20000  --seed 2
# validation set v3 (rebuilt from seeds; identical to the upgraded v2 items used here, verified)
python -c "from pathlib import Path; from training import valsets; from training.datagen import columns; \
  valsets.cached_items(Path('corpus/valset_v3.pkl'), columns.train_families(), [0, 1])"
# test set v1 (also built on demand by experiments/compare_test.py)
python experiments/compare_test.py --methods quantile
```
