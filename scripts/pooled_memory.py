"""NiMARE 0.22.1 two-sided subtraction with an exact bounded-memory quantile."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from nimare.meta.cbma.ale import (
    ALESubtraction,
    DEFAULT_FLOAT_DTYPE,
)


def absolute_quantile(values, q, chunk=32):
    # The linear quantile needs only two adjacent order statistics. Keep all
    # entries at and above the lower rank, discarding smaller entries in batches.
    rank = (values.size - 1) * np.asarray(q, dtype=values.dtype)
    lo = int(np.floor(rank))
    count = values.size - lo
    tail = np.empty(0, dtype=values.dtype)
    for start in range(0, len(values), chunk):
        v = np.concatenate((tail, np.abs(values[start : start + chunk]).ravel()))
        if len(v) > count:
            v.partition(len(v) - count)
            tail = v[-count:].copy()
        else:
            tail = v
    tail.partition(min(1, len(tail) - 1))
    return np.quantile(tail[:2], rank - lo)


class PooledSubtraction(ALESubtraction):
    """Specialize only the null-cluster loop for full-brain two-sided testing."""

    def _compute_cluster_nulls(
        self, iter_diff_values, voxel_thresh, n_iters, union_mask=None
    ):
        assert union_mask is None and len(iter_diff_values) == n_iters
        thr = absolute_quantile(iter_diff_values, 1 - voxel_thresh)
        print("Cluster threshold", thr, flush=True)
        # Padded C-order indices prevent wrap-around. Three positive directions
        # suffice for undirected six-neighbour connectivity.
        mask = self.masker.mask_img_.get_fdata().astype(bool)
        grid = np.flatnonzero(np.pad(mask, 1))
        assert grid.size == iter_diff_values.shape[1]
        strides = [1, mask.shape[2] + 2, (mask.shape[1] + 2) * (mask.shape[2] + 2)]
        sizes = np.zeros(n_iters, dtype=DEFAULT_FLOAT_DTYPE)
        masses = np.zeros_like(sizes)
        for i, row in enumerate(iter_diff_values):
            active = np.flatnonzero(np.abs(row) > thr)
            if not active.size:
                continue
            pos = grid[active]
            sign = row[active] > 0
            left = []
            right = []
            for stride in strides:
                j = np.searchsorted(pos, pos + stride)
                j = np.minimum(j, len(pos) - 1)
                ok = (pos[j] == pos + stride) & (sign == sign[j])
                left.extend(np.flatnonzero(ok))
                right.extend(j[ok])
            graph = csr_matrix(
                (np.ones(len(left), dtype=np.int8), (left, right)),
                shape=(len(pos), len(pos)),
            )
            _, ids = connected_components(graph, directed=False)
            sizes[i] = np.bincount(ids).max()
            masses[i] = np.bincount(ids, weights=np.abs(row[active]) - thr).max()
            if (i + 1) % 1000 == 0:
                print("Cluster nulls", i + 1, flush=True)
        return thr, sizes, masses
