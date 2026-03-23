import numpy as np

from src.micro_adaptation.features import rolling_mean_shift, rolling_variance


def test_rolling_mean_shift_monotonic_sequence() -> None:
    signal = [0, 1, 2, 3, 4]
    shifts = rolling_mean_shift(signal, window=3)
    # For a strictly increasing sequence, rolling means should increase
    assert np.all(shifts > 0)


def test_rolling_variance_constant_sequence() -> None:
    signal = [5, 5, 5, 5, 5]
    vars_ = rolling_variance(signal, window=3)
    assert np.allclose(vars_, 0.0)

