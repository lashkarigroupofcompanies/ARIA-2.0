"""Optional single-pass top eight for the two graph hops in StreamWindow."""
from functools import lru_cache
import warnings

import numpy as np

_KINDS = ("sequence", "inhibits", "bridge")


def _insert(ids, types, scores, a, b, first, best, keys):
    # Descending (score, nodes, relations), including duplicates. Negated
    # relation codes give the same ordering as their strings. b == -1 on hop 1.
    for i in range(len(ids)):
        dest = ids[i]
        if dest < 0 or dest >= len(scores):
            raise IndexError("Edge outside the active vocabulary")
        value = scores[dest]
        if value < best[7] or dest == a or dest == b or not value > -np.inf:
            continue
        key = (a, b, dest, first, -np.int64(types[i]))
        j = 7
        while j >= 0:
            if value < best[j]:
                break
            if value == best[j]:
                old = (keys[j, 0], keys[j, 1], keys[j, 2], keys[j, 3], keys[j, 4])
                if key <= old:
                    break
            if j < 7:
                best[j + 1] = best[j]
                for k in range(5):
                    keys[j + 1, k] = keys[j, k]
            j -= 1
        if j < 7:
            best[j + 1] = value
            for k in range(5):
                keys[j + 1, k] = key[k]


@lru_cache(maxsize=1)
def _kernel():
    # Compile once, outside the timed part of calibration. Numba is optional.
    try:
        from numba import njit
        from numba.core.config import DISABLE_JIT
        if DISABLE_JIT:
            return None
        fn = njit(_insert)
        fn(np.empty(0, np.int64), np.empty(0, np.uint8), np.empty(0, np.float32),
           0, -1, 0, np.empty(8, np.float32), np.empty((8, 5), np.int64))
        return fn
    except ImportError:
        return None
    except Exception as exc:
        warnings.warn(f"Using NumPy graph ranking. Numba initialization failed: {exc}")
        return None


def ranked_paths(memory, anchors, scores, insert):
    best = np.full(8, -np.inf, dtype=np.float32)
    keys = np.empty((8, 5), dtype=np.int64)
    for anchor in anchors:
        ids, types = memory.retrieval_edges(anchor)
        if len(ids):
            insert(ids, types, scores, anchor, -1, 0, best, keys)
    first = keys[:np.count_nonzero(best > -np.inf)].tolist()
    paths = [((a, d), (_KINDS[-kind],)) for a, _, d, _, kind in first]
    best.fill(-np.inf)
    for a, _, b, _, kind in first:
        ids, types = memory.retrieval_edges(b)
        if len(ids):
            insert(ids, types, scores, a, b, kind, best, keys)
    second = keys[:np.count_nonzero(best > -np.inf)].tolist()
    paths.extend(((a, b, d), (_KINDS[-k1], _KINDS[-k2])) for a, b, d, k1, k2 in second)
    return paths
