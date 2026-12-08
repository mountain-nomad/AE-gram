"""Error metrics.

Evaluation q-error uses the standard 1-row clamp::

    q = max(e, t) / min(e, t),   e = max(est, 1),  t = max(true, 1)   (rows)

The training surrogate (see training/losses.py) is ``log((e + 1) / (t + 1))``.
Since ``max(x, 1) <= x + 1 <= 2 max(x, 1)``, ``| |surrogate| - log q | <= log 2``.
The two are deliberately different: the surrogate is smooth, the metric is
the convention used in the literature. Model selection uses the metric.
"""

from __future__ import annotations

import numpy as np


def q_error(est, true) -> np.ndarray:
    e = np.maximum(np.asarray(est, dtype=np.float64), 1.0)
    t = np.maximum(np.asarray(true, dtype=np.float64), 1.0)
    return np.maximum(e / t, t / e)


def surrogate_log_ratio(est, true) -> np.ndarray:
    return np.log((np.asarray(est, dtype=np.float64) + 1.0) / (np.asarray(true, dtype=np.float64) + 1.0))


def summarize(est, true, table_rows: float) -> dict:
    est = np.asarray(est, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    q = q_error(est, true)
    pos = true > 0
    out = {
        "n": int(len(q)),
        "q_p50": float(np.percentile(q, 50)),
        "q_p90": float(np.percentile(q, 90)),
        "q_p95": float(np.percentile(q, 95)),
        "q_p99": float(np.percentile(q, 99)),
        "q_max": float(q.max()),
        "q_gmean": float(np.exp(np.mean(np.log(q)))),
        "share_true_zero": float(1.0 - pos.mean()),
        "q_p95_true_pos": float(np.percentile(q[pos], 95)) if pos.any() else float("nan"),
        "abs_err_over_N_mean": float(np.mean(np.abs(est - true)) / max(table_rows, 1.0)),
        "abs_err_over_N_p95": float(np.percentile(np.abs(est - true), 95) / max(table_rows, 1.0)),
    }
    return out


def selectivity_strata(true: np.ndarray, table_rows: float) -> np.ndarray:
    """Stratum labels: 0 empty, 1 (<0.1%), 2 [0.1%,1%), 3 [1%,10%), 4 (>=10%)."""
    s = np.asarray(true, dtype=np.float64) / max(table_rows, 1.0)
    return np.select([true <= 0, s < 1e-3, s < 1e-2, s < 1e-1], [0, 1, 2, 3], default=4)
