"""Joins on multi-column integer keys and a SciPy-free two-sample KS test, for fast-vs-stock comparisons.

Keys are int64 arrays [N] or [N, ncol] (e.g. (run, subrun, event) or (event, collection index, sequence)); every
operation is a sort/merge on a packed byte view of the rows: no per-row Python loops and no bit-packing limits.
"""
from __future__ import annotations

import numpy as np

__all__ = ["as_void", "join", "lookup", "index_of", "ks_2samp"]


def as_void(k):
    """Rows of an int64 key array as one opaque scalar each (sortable, comparable)."""
    k = np.asarray(k, np.int64)
    width = int(np.prod(k.shape[1:])) if k.ndim > 1 else 1
    k = np.ascontiguousarray(k.reshape(len(k), width))
    return k.view(np.dtype((np.void, k.dtype.itemsize * k.shape[1]))).ravel()


def join(ka, kb):
    """Indices (ia, ib) of the rows with equal keys in both arrays (keys unique within each side)."""
    _, ia, ib = np.intersect1d(as_void(ka), as_void(kb), assume_unique=False, return_indices=True)
    return ia, ib


def lookup(keys, table_keys, table_vals, missing=np.nan):
    """Many-to-one lookup: the table value of the row of table_keys equal to each row of keys (table keys must be
    unique: a repeated key silently returns one of its rows; index_of raises instead)."""
    vk, vt = as_void(keys), as_void(table_keys)
    out = np.full(len(vk), missing, dtype=float)
    if not len(vt):
        return out
    order = np.argsort(vt)
    pos = np.clip(np.searchsorted(vt[order], vk), 0, len(vt) - 1)
    hit = vt[order][pos] == vk
    out[hit] = np.asarray(table_vals, float)[order][pos[hit]]
    return out


def index_of(query, table, missing=-1):
    """Exact left join: the row of ``table`` holding each key of ``query``, ``missing`` where absent.

    Keys are 1-D arrays of any sortable dtype (structured unsigned keys above 2**63 included) or 2-D int64 arrays
    (one key per row, through :func:`as_void`). Duplicate table keys make the join ambiguous and raise ValueError."""
    q = as_void(query) if np.ndim(query) == 2 else np.asarray(query)
    t = as_void(table) if np.ndim(table) == 2 else np.asarray(table)
    if not len(t):
        return np.full(len(q), missing, dtype=np.int64)
    order = np.argsort(t)
    st = t[order]
    if np.any(st[1:] == st[:-1]):
        raise ValueError("duplicate/ambiguous keys in the join table")
    pos = np.minimum(np.searchsorted(st, q), len(t) - 1)
    return np.where(st[pos] == q, order[pos], missing)


def ks_2samp(a, b):
    """Two-sample KS statistic and asymptotic p-value (no SciPy dependency). (nan, nan) for an empty sample."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if not len(a) or not len(b):
        return float("nan"), float("nan")
    x = np.concatenate([a, b])
    d = np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b)))
    ne = len(a) * len(b) / (len(a) + len(b))
    lam = (np.sqrt(ne) + 0.12 + 0.11 / np.sqrt(ne)) * d
    k = np.arange(1, 101)
    if lam < 0.2:
        p = 1.0
    elif lam < 1.0:   # small-lambda (theta-function) form: the alternating series does not converge there
        cdf = np.sqrt(2 * np.pi) / lam * np.sum(np.exp(-((2 * k - 1) ** 2) * np.pi ** 2 / (8 * lam ** 2)))
        p = float(np.clip(1.0 - cdf, 0, 1))
    else:
        p = float(np.clip(2 * np.sum((-1) ** (k - 1) * np.exp(-2 * (k * lam) ** 2)), 0, 1))
    return float(d), p
