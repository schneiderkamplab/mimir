"""Replay source shuffles and project DFM15 coordinates through the new exclusions."""

import numpy as np
from numba import njit


def cuts(old, new, n):
    left, right = old.astype("i8").T
    p = new.astype("i8").clip(max=n)
    i = right.searchsorted(p, "right")
    p = p - np.r_[0, (right - left).cumsum()][i] - np.maximum(0, p - np.r_[left, n][i])
    return p[p[:, 1] > p[:, 0]]


def lookup(extra, n):
    left, right = extra.T.copy()
    return (
        left,
        right,
        np.r_[0, (right - left).cumsum()],
        right.searchsorted(np.arange(0, n + 65536, 65536, dtype="i8"), "right"),
    )


@njit(nogil=True)
def project(a, left, right, prefix, page):
    result = np.empty(len(a), np.uint64)
    for i, x in enumerate(a):
        j = page[x >> 16]
        while j < len(right) and right[j] <= x:
            j += 1
        result[i] = x - prefix[j]
    return result


def order(e, keep, added, stage_sizes):
    """Re-run each historical seed against the original pre-withdrawal row counts."""
    inherited = np.flatnonzero(keep)
    base = np.zeros(len(keep), np.int32)
    base[inherited] = 1
    offset = 0
    for n in stage_sizes:
        rng = np.random.default_rng(16000 + e)
        size = len(base) + n
        pos = np.sort(rng.choice(size, n, replace=False))
        ids = offset + rng.permutation(n)
        mask = np.ones(size, bool)
        mask[pos] = False
        combined = np.empty(size, np.int32)
        combined[mask] = base
        combined[pos] = np.where(added[ids], ids + 2, 0)
        base = combined
        offset += n
    return base[base != 0]
