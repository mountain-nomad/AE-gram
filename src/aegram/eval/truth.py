"""Exact ground truth from the sorted full column (native dtype, no float casts)."""

from __future__ import annotations

import numpy as np

from ..domain import to_native
from ..equiwidth import split_nulls


class ExactColumn:
    """Exact range counts over the non-null values of a column."""

    def __init__(self, values, null_count: int = 0):
        self.kind, self.sorted, self.table_rows = split_nulls(values, null_count)
        self.n_nonnull = len(self.sorted)

    def count_batch(self, los, his, lo_inclusive=True, hi_inclusive=True) -> np.ndarray:
        v = self.sorted
        lo_n = to_native(np.atleast_1d(np.asarray(los)), self.kind)
        hi_n = to_native(np.atleast_1d(np.asarray(his)), self.kind)
        lo_inc = np.broadcast_to(np.asarray(lo_inclusive, dtype=bool), lo_n.shape)
        hi_inc = np.broadcast_to(np.asarray(hi_inclusive, dtype=bool), hi_n.shape)
        left = np.where(lo_inc, np.searchsorted(v, lo_n, side="left"), np.searchsorted(v, lo_n, side="right"))
        right = np.where(hi_inc, np.searchsorted(v, hi_n, side="right"), np.searchsorted(v, hi_n, side="left"))
        return np.maximum(right - left, 0).astype(np.float64)
