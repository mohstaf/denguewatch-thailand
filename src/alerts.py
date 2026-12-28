from __future__ import annotations

import numpy as np

QCOLS = ["q05", "q25", "q50", "q75", "q95"]
QLEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]


def p_exceed(qrow, threshold):
    q = np.array([qrow[c] for c in QCOLS], float)
    if threshold <= q[0]:
        return 1.0 - 0.05 * (threshold / max(q[0], 1e-6))
    if threshold >= q[-1]:
        return max(0.0, 0.05 * (q[-1] / max(threshold, 1e-6)))
    return float(np.clip(1.0 - np.interp(threshold, q, QLEVELS), 0.0, 1.0))
