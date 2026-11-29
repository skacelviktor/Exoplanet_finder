"""Tests for exoplanet_finder.dataset.load."""

import numpy as np
import pytest

from exoplanet_finder.dataset.build import append_example
from exoplanet_finder.dataset.load import has_negative_flux, load_dataset

N_BINS = 8


def write_file(h5_path, rows):
    """Write a small dataset file; rows are (kepoi_name, kepid, label, flux)."""
    for name, kepid, label, value in rows:
        append_example(
            h5_path, name, kepid, label, np.array([0.0, 0.0, 1.0]),
            np.full((3, N_BINS), value), N_BINS, 2.0,
        )


def test_load_dataset_reads_every_field_and_the_settings(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"
    write_file(h5_path, [("K00001.01", 101, 1, 0.99), ("K00002.01", 102, 0, 0.98)])

    # Act
    data = load_dataset(h5_path)

    # Assert
    assert data["channels"].shape == (2, 3, N_BINS)
    np.testing.assert_allclose(data["channels"][1], 0.98, rtol=1e-6)
    assert data["flags"].tolist() == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    assert data["label"].tolist() == [1, 0]
    assert data["kepid"].tolist() == [101, 102]
    assert data["kepoi_name"].tolist() == ["K00001.01", "K00002.01"]
    assert (data["n_bins"], data["n_durations"]) == (N_BINS, 2.0)


def test_load_dataset_gives_numpy_arrays_with_str_names(tmp_path):
    # Arrange
    h5_path = tmp_path / "dataset.h5"
    write_file(h5_path, [("K00001.01", 101, 1, 0.99)])

    # Act
    data = load_dataset(h5_path)

    # Assert: plain str (not bytes), so names compare with "K00001.01".
    assert isinstance(data["kepoi_name"], np.ndarray)
    assert isinstance(data["kepoi_name"][0], str)
    assert isinstance(data["n_bins"], int)
    assert isinstance(data["n_durations"], float)


def test_has_negative_flux_marks_only_rows_below_zero():
    # Arrange: a normal row, a row dipping below 0, and a total eclipse at 0.
    channels = np.ones((3, 3, N_BINS), dtype=np.float32)
    channels[1, 2, 4] = -0.5
    channels[2, 0, 3:5] = 0.0
    original = channels.copy()

    # Act
    mask = has_negative_flux(channels)

    # Assert
    assert mask.tolist() == [False, True, False]
    np.testing.assert_array_equal(channels, original)


def test_load_dataset_names_a_missing_file(tmp_path):
    # Arrange
    missing = tmp_path / "no_such_dataset.h5"

    # Act / Assert
    with pytest.raises(FileNotFoundError, match="no_such_dataset.h5"):
        load_dataset(missing)
