"""Tests for exoplanet_finder.dataset.scaling."""

import numpy as np
import pytest

from exoplanet_finder.dataset.scaling import MIN_STD, scale_by_std

N_BINS = 100


def example(depth_odd, depth_even=None, depth_secondary=0.0, noise=0.0, seed=0):
    """One example (1, 3, N_BINS): box dips in the middle half of the window."""
    rng = np.random.default_rng(seed)
    depth_even = depth_odd if depth_even is None else depth_even
    channels = 1.0 + noise * rng.standard_normal((1, 3, N_BINS))
    dip = slice(25, 75)
    channels[0, 0, dip] -= depth_odd
    channels[0, 1, dip] -= depth_even
    channels[0, 2, dip] -= depth_secondary
    return channels.astype(np.float32)


def test_baseline_becomes_zero_and_each_example_has_std_one():
    # Act
    scaled, _ = scale_by_std(example(0.01))

    # Assert
    np.testing.assert_allclose(scaled[0, :, :20], 0.0, atol=1e-5)
    assert scaled[0].std() == pytest.approx(1.0, rel=1e-4)


def test_ratios_between_channels_stay_the_same():
    # Arrange: odd dip 1%, even dip 0.5%, secondary eclipse 0.3% (30% of odd).
    channels = example(0.01, depth_even=0.005, depth_secondary=0.003)

    # Act
    scaled, _ = scale_by_std(channels)

    # Assert
    odd, even, secondary = scaled[0, :, 50]
    assert even / odd == pytest.approx(0.5, rel=1e-3)
    assert secondary / odd == pytest.approx(0.3, rel=1e-3)


def test_a_filled_channel_becomes_zero():
    # Arrange: the secondary channel is filler (all 1.0).
    channels = example(0.01)
    channels[0, 2] = 1.0

    # Act
    scaled, _ = scale_by_std(channels)

    # Assert
    np.testing.assert_array_equal(scaled[0, 2], 0.0)


def test_each_example_gets_its_own_scale():
    # Arrange: a 100 ppm planet and a 30% eclipse in the same batch.
    channels = np.concatenate([example(1e-4), example(0.3)])

    # Act
    scaled, log_std = scale_by_std(channels)

    # Assert: after scaling both dips have the same size; the log keeps the depth.
    np.testing.assert_allclose(scaled[0], scaled[1], atol=1e-3)
    assert log_std[1] - log_std[0] == pytest.approx(np.log10(0.3 / 1e-4), abs=1e-3)


def test_log_std_is_log10_of_the_standard_deviation():
    # Arrange
    channels = example(0.02, noise=1e-3)
    std = (channels.astype(np.float64) - 1.0).std()

    # Act
    _, log_std = scale_by_std(channels)

    # Assert
    assert log_std[0] == pytest.approx(np.log10(std), abs=1e-4)


@pytest.mark.parametrize("std", [0.0, 1e-9], ids=["exactly-flat", "below-threshold"])
def test_a_flat_example_is_not_scaled_and_its_log_is_finite(std):
    # Arrange: zero or rounding-level variation around 1.0.
    rng = np.random.default_rng(0)
    channels = (1.0 + std * rng.standard_normal((1, 3, N_BINS))).astype(np.float64)

    # Act
    scaled, log_std = scale_by_std(channels)

    # Assert: values stay at about 0 (not blown up), and the log is -6.
    assert np.abs(scaled).max() < 1e-6
    assert log_std[0] == pytest.approx(np.log10(MIN_STD))
    assert np.isfinite(scaled).all() and np.isfinite(log_std).all()


def test_returns_float32_and_leaves_the_input_unchanged():
    # Arrange
    channels = example(0.01)
    original = channels.copy()

    # Act
    scaled, log_std = scale_by_std(channels)

    # Assert
    assert scaled.dtype == np.float32 and log_std.dtype == np.float32
    assert scaled.shape == channels.shape and log_std.shape == (1,)
    np.testing.assert_array_equal(channels, original)
