"""Equal-memory comparisons measured on each method's real serialized layout."""

from __future__ import annotations

from typing import Callable


def max_buckets_for_budget(build: Callable[[int], object], budget_bytes: int, b_max: int = 1 << 16):
    """Largest B (found by search) with ``len(build(B).to_bytes()) <= budget_bytes``.

    Sizes are measured from the actual serialized bytes, never assumed. The
    returned B satisfies ``size(B) <= budget < size(B + 1)``. Sizes can be
    slightly non-monotone in B for shape-enriched histograms (the number of
    non-empty buckets varies), in which case the result is a local boundary.
    Returns ``(B, histogram)`` or ``(0, None)`` if even B = 1 does not fit.
    """

    def size(b):
        h = build(b)
        return len(h.to_bytes()), h

    s1, h1 = size(1)
    if s1 > budget_bytes:
        return 0, None
    lo, h_lo = 1, h1
    hi = 2
    while hi <= b_max:
        s, h = size(hi)
        if s > budget_bytes:
            break
        lo, h_lo = hi, h
        hi *= 2
    else:
        return lo, h_lo
    while hi - lo > 1:
        mid = (lo + hi) // 2
        s, h = size(mid)
        if s <= budget_bytes:
            lo, h_lo = mid, h
        else:
            hi = mid
    return lo, h_lo
