from typing import Sequence

import numpy as np


def rolling_mean_shift(signal: Sequence[float], window: int = 5) -> np.ndarray:
    """Difference between two consecutive rolling means."""
    arr = np.asarray(signal, dtype=float)
    if len(arr) <= window:
        return np.zeros(0, dtype=float)

    shifts = []
    for i in range(len(arr) - window):
        first = np.mean(arr[i : i + window])
        second = np.mean(arr[i + 1 : i + window + 1])
        shifts.append(second - first)
    return np.asarray(shifts, dtype=float)


def rolling_variance(signal: Sequence[float], window: int = 5) -> np.ndarray:
    """Rolling variance over a sliding window."""
    arr = np.asarray(signal, dtype=float)
    if len(arr) <= window:
        return np.zeros(0, dtype=float)

    vars_ = [
        np.var(arr[i : i + window])
        for i in range(len(arr) - window + 1)
    ]
    return np.asarray(vars_, dtype=float)

