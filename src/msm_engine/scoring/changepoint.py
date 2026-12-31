"""Offline structural regime-shift detection via ruptures.Pelt (Killick et al., 2012)."""

from __future__ import annotations

import numpy as np
import ruptures as rpt


def detect_regime_shifts(
    trajectory: np.ndarray,
    *,
    penalty: float = 6.0,
    min_size: int = 5,
) -> list[int]:
    """Detect sustained structural change-point indices using PELT with an RBF kernel.

    Returns 0-based indices where a regime shift occurs (excluding the terminal length).
    """
    arr = np.asarray(trajectory, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n = arr.shape[0]
    if n < max(2 * min_size + 2, 12):
        return []

    # Replace any non-finite rows with column medians so RBF kernel stays finite
    cleaned = arr.copy()
    for col in range(cleaned.shape[1]):
        mask = np.isfinite(cleaned[:, col])
        if not np.any(mask):
            cleaned[:, col] = 0.0
        elif not np.all(mask):
            cleaned[~mask, col] = float(np.median(cleaned[mask, col]))

    if float(np.std(cleaned)) < 1e-9:
        return []

    algo = rpt.Pelt(model="rbf", min_size=min_size, jump=1).fit(cleaned)
    bkps = algo.predict(pen=penalty)
    # ruptures always appends `n` as the final endpoint; strip it
    return [int(idx) for idx in bkps if 0 < int(idx) < n]
