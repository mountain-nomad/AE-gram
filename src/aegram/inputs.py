"""Closed-form per-bucket statistics shared by histogram build and training.

Every shape producer (encoders, quantile spline, shrinkage, direct fit) reads
its per-bucket inputs from one :class:`BucketInputs` object, so the build path
and the training corpus compute them with the same code. All quantities are
closed form (no fitting) and computed lazily, with their wall time recorded
in ``timings`` so build-time measurements include them.

Quantities, for a bucket ``b`` with ``n`` sample values in sorted order:

* ``ecdf(grid)`` - right-continuous ECDF on the normalized bucket domain
  (integer columns spread each value uniformly over its unit ``[v, v + 1)``).
* ``quantile_knots()`` - exact sample quantile spline ``make_valid([q(1/3),
  1/3, q(2/3), 2/3])``. With ``c = j n / 3`` (``j = 1, 2``) the element
  ``i = ceil(c) - 1`` (0-based) is the one whose ECDF step contains level
  ``c / n``:

  - float columns: type-1 sample quantile, ``q = t_i`` (the value itself);
  - integer columns: exact inverse of the unit-spread ECDF,
    ``q = (rel_i + (c - L) / m) / w`` where ``L`` is the number of bucket
    values below ``v_i``, ``m`` the multiplicity of ``v_i``, ``rel_i`` its
    offset from the bucket start and ``w`` the bucket width (all exact
    integers until the final division).

* ``atom_stats()`` - ``J``: the largest fraction of the bucket's sample that
  shares one exact value (1 / n when all values are distinct); ``u``: the
  normalized width of one value's unit (``1 / w`` for integer columns, 0 for
  float columns).
"""

from __future__ import annotations

import time

import numpy as np

from .features import FINE_GRID, FINE_M
from .spline import make_valid

THIRDS = (1, 2)


class BucketInputs:
    """Per-bucket inputs for the non-empty buckets ``buckets`` of one build.

    ``sorted_vals`` are the (non-null, in-domain) values in native dtype,
    sorted; ``pos, starts, ends`` come from ``dom.bucket_ranges(sorted_vals)``.
    """

    def __init__(self, dom, sorted_vals, pos, starts, ends, buckets, n_eff=None):
        self.dom = dom
        self.v = sorted_vals
        self.pos = pos
        self.starts = starts
        self.ends = ends
        self.buckets = np.asarray(buckets, dtype=np.int64)
        self.n_int = (ends - starts)[self.buckets].astype(np.int64)
        if np.any(self.n_int <= 0):
            raise ValueError("BucketInputs needs non-empty buckets")
        self.n = self.n_int.astype(np.float64)
        self.n_eff = None if n_eff is None else np.asarray(n_eff, dtype=np.float64)
        self.timings: dict[str, float] = {}
        self._ecdf: dict[bytes, np.ndarray] = {}
        self._q = None
        self._atoms = None

    def __len__(self):
        return len(self.buckets)

    def _tick(self, key, t0):
        self.timings[key] = self.timings.get(key, 0.0) + time.perf_counter() - t0

    # ---------------------------------------------------------------- ECDF
    def ecdf(self, grid) -> np.ndarray:
        grid = np.asarray(grid, dtype=np.float64)
        key = grid.tobytes()
        if key not in self._ecdf:
            t0 = time.perf_counter()
            self._ecdf[key] = self.dom.ecdf_on_grid(self.pos, self.starts, self.ends, self.buckets, grid)
            self._tick("ecdf", t0)
        return self._ecdf[key]

    # ----------------------------------------------------------- quantiles
    def quantile_knots(self) -> np.ndarray:
        if self._q is None:
            t0 = time.perf_counter()
            self._q = make_valid(self.raw_quantiles())
            self._tick("quantiles", t0)
        return self._q

    def raw_quantiles(self) -> np.ndarray:
        """``[q(1/3), 1/3, q(2/3), 2/3]`` before projection onto valid knots."""
        st = self.starts[self.buckets].astype(np.int64)
        n = self.n_int
        xs = []
        for j in THIRDS:
            k = (j * n + 2) // 3  # ceil(j n / 3) >= 1
            idx = st + k - 1
            vi = self.v[idx]
            L = np.searchsorted(self.v, vi, side="left").astype(np.int64) - st
            R = np.searchsorted(self.v, vi, side="right").astype(np.int64) - st
            t, unit = self.dom.in_bucket_pos(self.v, idx, self.buckets)
            frac = (j * n - 3 * L).astype(np.float64) / (3.0 * (R - L).astype(np.float64))
            xs.append(t + unit * frac)
        return np.stack([xs[0], np.full(len(n), 1.0 / 3.0), xs[1], np.full(len(n), 2.0 / 3.0)], axis=1)

    # --------------------------------------------------------------- atoms
    def atom_stats(self) -> tuple[np.ndarray, np.ndarray]:
        if self._atoms is None:
            t0 = time.perf_counter()
            v = self.v
            # longest run of equal values per bucket (runs never cross buckets: equal
            # values share a bucket). Only runs of length >= 2 are materialized.
            jmax = np.ones(self.dom.B, dtype=np.int64)
            if len(v) > 1:
                neq = v[1:] != v[:-1]
                n_runs = 1 + int(np.count_nonzero(neq))
                if n_runs < len(v):
                    if 2 * n_runs <= len(v):  # many ties: walk all runs
                        run_start = np.concatenate([[0], np.flatnonzero(neq) + 1])
                        run_len = np.diff(np.append(run_start, len(v)))
                    else:  # few ties: walk tied positions only
                        tied = np.flatnonzero(~neq)
                        first = np.concatenate([[0], np.flatnonzero(np.diff(tied) != 1) + 1])
                        run_start = tied[first]
                        run_len = np.diff(np.append(first, len(tied))) + 1
                    rb = np.searchsorted(self.starts, run_start, side="right") - 1
                    seg = np.concatenate([[0], np.flatnonzero(np.diff(rb)) + 1])
                    jmax[rb[seg]] = np.maximum(jmax[rb[seg]], np.maximum.reduceat(run_len, seg))
            J = jmax[self.buckets].astype(np.float64) / self.n
            if hasattr(self.dom, "widths"):
                u = 1.0 / self.dom.widths[self.buckets]
            else:
                u = np.zeros(len(self.buckets))
            self._atoms = (J, u)
            self._tick("atoms", t0)
        return self._atoms

    # -------------------------------------------------------------- subset
    def subset(self, mask) -> "BucketInputs":
        idx = np.flatnonzero(mask) if np.asarray(mask).dtype == bool else np.asarray(mask)
        out = BucketInputs.__new__(BucketInputs)
        out.dom, out.v, out.pos, out.starts, out.ends = self.dom, self.v, self.pos, self.starts, self.ends
        out.buckets = self.buckets[idx]
        out.n_int, out.n = self.n_int[idx], self.n[idx]
        out.n_eff = None if self.n_eff is None else self.n_eff[idx]
        out.timings = self.timings  # shared: costs accumulate on the parent
        out._ecdf = {k: e[idx] for k, e in self._ecdf.items()}
        out._q = None if self._q is None else self._q[idx]
        out._atoms = None if self._atoms is None else (self._atoms[0][idx], self._atoms[1][idx])
        return out


class PrecomputedInputs:
    """Same interface as :class:`BucketInputs`, backed by stored arrays.

    Used for training and model selection: ``ecdf_fine`` holds the ECDF on
    :data:`aegram.features.FINE_GRID`; any grid that is a subset of it is
    served exactly.
    """

    def __init__(self, ecdf_fine, n_eff, base, J, u, n):
        self.ecdf_fine = np.asarray(ecdf_fine)
        self.n_eff = np.asarray(n_eff, dtype=np.float64)
        self._q = np.asarray(base, dtype=np.float64)
        self._atoms = (np.asarray(J, dtype=np.float64), np.asarray(u, dtype=np.float64))
        self.n = np.asarray(n, dtype=np.float64)
        self.timings: dict[str, float] = {}

    def __len__(self):
        return len(self.n_eff)

    def ecdf(self, grid) -> np.ndarray:
        grid = np.asarray(grid, dtype=np.float64)
        idx = np.rint(grid * (FINE_M - 1)).astype(np.int64)
        if not np.array_equal(FINE_GRID[idx], grid):
            raise ValueError("grid is not a subset of FINE_GRID")
        return self.ecdf_fine[:, idx].astype(np.float64)

    def quantile_knots(self) -> np.ndarray:
        return self._q

    def atom_stats(self):
        return self._atoms

    def subset(self, mask) -> "PrecomputedInputs":
        idx = np.flatnonzero(mask) if np.asarray(mask).dtype == bool else np.asarray(mask)
        return PrecomputedInputs(self.ecdf_fine[idx], self.n_eff[idx], self._q[idx], self._atoms[0][idx],
                                 self._atoms[1][idx], self.n[idx])
