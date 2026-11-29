"""Load the built dataset file into memory as numpy arrays."""

from pathlib import Path

import h5py
import numpy as np


def load_dataset(h5_path: str | Path) -> dict:
    """Read every row of the HDF5 dataset file into memory.

    The whole file (about 41 MB for the full dataset) fits in memory, so
    everything is read at once.

    Args:
        h5_path: The HDF5 file written by ``build_dataset()``.

    Returns:
        A dict with:

        - ``"channels"``: (N, 3, n_bins) float32, odd / even / secondary
        - ``"flags"``: (N, 3) float32, 1.0 where a channel was filled
        - ``"label"``: (N,) int8, 1 = planet, 0 = not planet
        - ``"kepid"``: (N,) int64, the star
        - ``"kepoi_name"``: (N,) numpy array of ``str``, the KOI
        - ``"n_bins"``: int and ``"n_durations"``: float, the settings the
          file was built with (its attributes)

    Raises:
        FileNotFoundError: If there is no file at ``h5_path``.
    """
    h5_path = Path(h5_path)

    if not h5_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {h5_path}. "
            "Build it first with scripts/build_full_dataset.py."
        )

    with h5py.File(h5_path, "r") as f:
        channels = np.array(f["channels"][:], dtype=np.float32)
        flags = np.array(f["flags"][:], dtype=np.float32)
        label = np.array(f["label"][:], dtype=np.int8)
        kepid = np.array(f["kepid"][:], dtype=np.int64)
        kepoi_name = np.array(list(f["kepoi_name"].asstr()[:]), dtype=np.str_)
        n_bins = int(f.attrs["n_bins"])
        n_durations = float(f.attrs["n_durations"])

    return {
        "channels": channels,
        "flags": flags,
        "label": label,
        "kepid": kepid,
        "kepoi_name": kepoi_name,
        "n_bins": n_bins,
        "n_durations": n_durations,
    }


def has_negative_flux(channels: np.ndarray) -> np.ndarray:
    """Mark the examples whose flux goes below zero anywhere.

    A star can't be fainter than nothing, so negative flux means the
    flattening went wrong for that example. Exactly zero is allowed: a
    total eclipse can block all the light.

    Args:
        channels: (N, 3, n_bins) channel values. Not modified.

    Returns:
        (N,) boolean array, True for examples with any value below 0.
    """
    return (channels < 0).any(axis=(1, 2))
