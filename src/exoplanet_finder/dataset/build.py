"""Build the training dataset: one HDF5 row per KOI, a failure log, and resume.

The HDF5 file holds five datasets that grow by one row per KOI:

- ``channels``: (N, 3, n_bins) float32, the CNN input (odd, even, secondary)
- ``flags``: (N, 3) float32, 1.0 where a channel was filled
- ``label``: (N,) int8, 1 = planet (CONFIRMED), 0 = not planet (FALSE POSITIVE)
- ``kepid``: (N,) int64, the star, for a split that keeps a star's KOIs together
- ``kepoi_name``: (N,) text, which KOI the row is

and the settings it was built with as the file attributes ``n_bins`` and
``n_durations``. Failures go to a CSV log with the columns
``time, kepoi_name, kepid, error_type, message``.

The tests replace ``get_lightcurve`` and ``build_signal_input`` in this
module with fakes, so keep calling them by those names.
"""

from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from exoplanet_finder.data_preparation.signal_input import build_signal_input
from exoplanet_finder.data_preparation.transform_units import hours_to_days
from exoplanet_finder.download_data.download import get_lightcurve


def _raise_if_ctrl_c(err: Exception) -> None:
    """Raise ``KeyboardInterrupt`` if ``err`` is a Ctrl+C that a library disguised.

    lightkurve's ``lk.read()`` catches every exception, Ctrl+C included, and
    raises ``LightkurveError("... This file may be corrupt ...")`` from it.
    The per-KOI ``except Exception`` would then log a healthy file as corrupt
    and go on instead of stopping. This walks the chain of causes.
    """
    cause: BaseException | None = err
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, KeyboardInterrupt):
            raise KeyboardInterrupt from err
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__


def select_training_kois(table: pd.DataFrame) -> pd.DataFrame:
    """Return the KOIs used for training, with their labels.

    Keeps only rows whose ``koi_disposition`` is ``"CONFIRMED"`` or
    ``"FALSE POSITIVE"`` (CANDIDATEs have no final answer), in the table's
    order, with a new 0..n-1 index. Adds two columns:

    - ``label``: 1 for CONFIRMED (planet), 0 for FALSE POSITIVE (not planet)
    - ``koi_duration_days``: ``koi_duration`` (hours) converted with
      ``hours_to_days()``

    Args:
        table: The KOI table with at least ``kepoi_name``, ``kepid``,
            ``koi_disposition`` and ``koi_duration``.

    Returns:
        A new DataFrame. The input table is not modified.
    """
    new_table = table[
        table["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])
    ].reset_index(drop=True)
    new_table["label"] = (new_table["koi_disposition"] == "CONFIRMED").astype(int)
    new_table["koi_duration_days"] = hours_to_days(new_table["koi_duration"])

    return new_table


def log_failure(
    log_path: str | Path, kepoi_name: str, kepid: int, error: Exception
) -> None:
    """Append one failed KOI to the CSV failure log.

    Creates the file with a header line
    ``time,kepoi_name,kepid,error_type,message`` if it doesn't exist yet,
    then adds one line: the current time (UTC, ISO 8601, e.g.
    ``2026-11-21T10:00:00+00:00``), the KOI, its star, the error's class
    name (e.g. ``LookupError``) and ``str(error)``. Written with Python's
    ``csv`` module, so commas, quotes and line breaks inside the message
    don't break the file.

    Args:
        log_path: The CSV log file.
        kepoi_name: The KOI that failed.
        kepid: Its star.
        error: The exception that was raised.
    """
    log_path = Path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        log_path.parent.mkdir(parents=True, exist_ok=True)

        columns = np.array(["time", "kepoi_name", "kepid", "error_type", "message"])
        pd.DataFrame(columns=columns).to_csv(log_path, index=False)

    row = pd.DataFrame(
        [
            {
                "time": datetime.now(UTC).isoformat(),
                "kepoi_name": kepoi_name,
                "kepid": kepid,
                "error_type": type(error).__name__,
                "message": str(error),
            }
        ]
    )

    row.to_csv(log_path, mode="a", header=False, index=False)


def append_example(
    h5_path: str | Path,
    kepoi_name: str,
    kepid: int,
    label: int,
    flags: np.ndarray,
    channels: np.ndarray,
    n_bins: int,
    n_durations: float,
) -> None:
    """Add one KOI as a new row of the HDF5 dataset file, then close the file.

    The first call creates the file, its five datasets (see the module
    docstring; each can grow along its first axis) and the attributes
    ``n_bins`` and ``n_durations``. Every call grows each dataset by one
    row and writes the KOI into it. The file is opened only for this one
    write and closed again, so a crash between KOIs can't damage it.

    Args:
        h5_path: The HDF5 dataset file.
        kepoi_name: The KOI's name, e.g. ``"K00752.01"``.
        kepid: Its star.
        label: 1 = planet, 0 = not planet.
        flags: Shape (3,), from ``build_signal_input()``.
        channels: Shape (3, n_bins), from ``build_signal_input()``.
        n_bins: Number of bins the channels were built with.
        n_durations: Window width (in transit durations) they were built with.

    Raises:
        ValueError: If the file was built with a different ``n_bins`` or
            ``n_durations``, or if ``channels`` is not shape (3, n_bins) or
            ``flags`` not shape (3,). Nothing is written in that case.
    """
    if flags.shape != (3,):
        raise ValueError(f"Expected flags shape (3,), got {flags.shape}")
    if channels.shape != (3, n_bins):
        raise ValueError(f"Expected channels shape (3, {n_bins}), got {channels.shape}")

    h5_path = Path(h5_path)
    is_new = not h5_path.exists()

    if is_new:
        h5_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "a") as f:
        if is_new:
            f.attrs["n_bins"] = n_bins
            f.attrs["n_durations"] = n_durations

            str_dtype = h5py.string_dtype(encoding="utf-8")
            f.create_dataset(
                "kepoi_name", shape=(0,), maxshape=(None,), dtype=str_dtype
            )
            f.create_dataset("kepid", shape=(0,), maxshape=(None,), dtype=np.int64)
            f.create_dataset("label", shape=(0,), maxshape=(None,), dtype=np.int8)
            f.create_dataset(
                "flags", shape=(0, 3), maxshape=(None, 3), dtype=np.float32
            )
            f.create_dataset(
                "channels",
                shape=(0, 3, n_bins),
                maxshape=(None, 3, n_bins),
                dtype=np.float32,
            )
        else:
            if f.attrs["n_bins"] != n_bins or not np.isclose(
                f.attrs["n_durations"], n_durations
            ):
                raise ValueError(
                    f"File parameters (n_bins={f.attrs['n_bins']}, "
                    f"n_durations={f.attrs['n_durations']}) do not match "
                    f"(n_bins={n_bins}, n_durations={n_durations})."
                )

        idx = f["kepoi_name"].shape[0]
        for name in ("kepoi_name", "kepid", "label", "flags", "channels"):
            f[name].resize(idx + 1, axis=0)

        f["kepoi_name"][idx] = kepoi_name
        f["kepid"][idx] = kepid
        f["label"][idx] = label
        f["flags"][idx] = flags
        f["channels"][idx] = channels


def pop_last_example(h5_path: str | Path) -> str | None:
    """Remove the last saved row and return its KOI name, so it can be redone.

    If the datasets have different lengths (a write was interrupted between
    them), all of them are first cut to the shortest length, which removes
    the half-written row. Then the last complete row is removed from every
    dataset.

    Args:
        h5_path: The HDF5 dataset file.

    Returns:
        The ``kepoi_name`` of the removed row, or None if the file doesn't
        exist or holds no complete row.
    """
    h5_path = Path(h5_path)

    if not h5_path.is_file():
        return None

    datasets = ("kepoi_name", "kepid", "label", "flags", "channels")

    with h5py.File(h5_path, "a") as f:
        min_len = min(f[name].shape[0] for name in datasets)

        if min_len == 0:
            for name in datasets:
                if f[name].shape[0] > 0:
                    f[name].resize(0, axis=0)
            return None

        kepoi = f["kepoi_name"].asstr()[min_len - 1]
        for name in datasets:
            f[name].resize(min_len - 1, axis=0)

    return kepoi


def read_failed_kois(log_path: str | Path, h5_path: str | Path) -> list[str]:
    """Return the logged KOIs that still aren't saved in the dataset file.

    Args:
        log_path: The CSV failure log. If it doesn't exist, nothing failed.
        h5_path: The HDF5 dataset file. If it doesn't exist, nothing is
            saved yet.

    Returns:
        Each such ``kepoi_name`` once, in the order of its first failure.
    """
    log_path = Path(log_path)
    h5_path = Path(h5_path)

    if not log_path.is_file():
        return []

    if h5_path.is_file():
        with h5py.File(h5_path, "r") as f:
            saved = set(f["kepoi_name"].asstr()[:])
    else:
        saved = set()

    failure_data = pd.read_csv(log_path, dtype={"kepoi_name": str})
    return list(
        dict.fromkeys(name for name in failure_data["kepoi_name"] if name not in saved)
    )


def build_dataset(
    kois: pd.DataFrame,
    all_kois: pd.DataFrame,
    h5_path: str | Path,
    log_path: str | Path,
    light_curves_dir: str | Path,
    n_bins: int,
    n_durations: float,
) -> tuple[int, int]:
    """Build the dataset file from the training KOIs, or continue building it.

    Steps:
        1. If the file exists with a different ``n_bins`` or ``n_durations``,
           raise ``ValueError`` before touching anything.
        2. ``pop_last_example()`` removes the last saved row, so that KOI is
           redone (it may have been interrupted while being saved).
        3. Go through ``kois`` from the top and skip every KOI whose
           ``kepoi_name`` is already saved. For each other KOI: load its
           star's light curve with ``get_lightcurve()``, build its input
           with ``build_signal_input()`` using **all** KOIs of its star from
           ``all_kois`` (so CANDIDATEs are masked too), and save it with
           ``append_example()``.
        4. Any ``Exception`` for one KOI is written to the log with
           ``log_failure()`` and the loop moves on. ``KeyboardInterrupt``
           (Ctrl+C) is not caught, even when a library wraps it in another
           error (lightkurve reports it as a corrupt file): stop any time,
           then call this again to continue.

    Args:
        kois: Training KOIs from ``select_training_kois()``.
        all_kois: The full KOI table, including CANDIDATEs, with a
            ``koi_duration_days`` column; used only for the flatten masks.
        h5_path: The HDF5 dataset file.
        log_path: The CSV failure log.
        light_curves_dir: Folder for the light curves, e.g.
            ``LIGHT_CURVES_DIR``.
        n_bins: Number of bins per channel.
        n_durations: Window width in transit durations.

    Returns:
        ``(saved, failed)``: how many KOIs this call saved and logged as
        failed.

    Raises:
        ValueError: If the existing file was built with other settings.
    """
    h5_path = Path(h5_path)

    if h5_path.is_file():
        with h5py.File(h5_path, "r") as f:
            if f.attrs["n_bins"] != n_bins or not np.isclose(
                f.attrs["n_durations"], n_durations
            ):
                raise ValueError(
                    f"File parameters (n_bins={f.attrs['n_bins']}, "
                    f"n_durations={f.attrs['n_durations']}) do not match "
                    f"(n_bins={n_bins}, n_durations={n_durations})."
                )

    pop_last_example(h5_path)

    if h5_path.is_file():
        with h5py.File(h5_path, "r") as f:
            saved = set(f["kepoi_name"].asstr()[:])
    else:
        saved = set()

    successed_saved = 0
    failed = 0
    progress = tqdm(kois.iterrows(), total=len(kois), desc="building", unit="KOI")

    for _, koi in progress:
        kepoi_name = koi["kepoi_name"]
        kepid = int(koi["kepid"])

        if kepoi_name in saved:
            continue

        try:
            lc = get_lightcurve(kepid, light_curves_dir)

            star_kois = all_kois[all_kois["kepid"] == kepid]

            flags, channels = build_signal_input(
                koi, star_kois, lc, n_bins=n_bins, n_durations=n_durations
            )

            append_example(
                h5_path,
                kepoi_name,
                kepid,
                int(koi["label"]),
                flags,
                channels,
                n_bins,
                n_durations,
            )
            saved.add(kepoi_name)
            successed_saved += 1
        except Exception as err:  # noqa: BLE001
            _raise_if_ctrl_c(err)
            log_failure(log_path, kepoi_name, kepid, err)
            failed += 1

    return (successed_saved, failed)


def retry_failures(
    kois: pd.DataFrame,
    all_kois: pd.DataFrame,
    h5_path: str | Path,
    log_path: str | Path,
    light_curves_dir: str | Path,
    n_bins: int,
    n_durations: float,
) -> tuple[int, int]:
    """Try again every KOI from ``read_failed_kois()``.

    Runs the same per-KOI steps as ``build_dataset()`` for the logged KOIs
    that are in ``kois`` and not saved yet. KOIs that fail again are logged
    again. Run it after ``build_dataset()`` has finished.

    Args:
        kois: Training KOIs from ``select_training_kois()``.
        all_kois: The full KOI table, for the flatten masks.
        h5_path: The HDF5 dataset file.
        log_path: The CSV failure log.
        light_curves_dir: Folder for the light curves.
        n_bins: Number of bins per channel.
        n_durations: Window width in transit durations.

    Returns:
        ``(saved, failed)``: how many retried KOIs were saved and how many
        failed again.
    """
    h5_path = Path(h5_path)

    if h5_path.is_file():
        with h5py.File(h5_path, "r") as f:
            if f.attrs["n_bins"] != n_bins or not np.isclose(
                f.attrs["n_durations"], n_durations
            ):
                raise ValueError(
                    f"File parameters (n_bins={f.attrs['n_bins']}, "
                    f"n_durations={f.attrs['n_durations']}) do not match "
                    f"(n_bins={n_bins}, n_durations={n_durations})."
                )

    successed_saved = 0
    failed = 0
    iter_kois = read_failed_kois(log_path, h5_path)
    progress = tqdm(iter_kois, total=len(iter_kois), desc="building", unit="KOI")

    for kepoi_name in progress:
        matches = kois.loc[kois["kepoi_name"] == kepoi_name]
        if matches.empty:
            continue

        koi = matches.iloc[0]

        kepid = int(koi["kepid"])

        try:
            lc = get_lightcurve(kepid, light_curves_dir)

            star_kois = all_kois[all_kois["kepid"] == kepid]

            flags, channels = build_signal_input(
                koi, star_kois, lc, n_bins=n_bins, n_durations=n_durations
            )

            append_example(
                h5_path,
                kepoi_name,
                kepid,
                int(koi["label"]),
                flags,
                channels,
                n_bins,
                n_durations,
            )
            successed_saved += 1
        except Exception as err:  # noqa: BLE001
            _raise_if_ctrl_c(err)
            log_failure(log_path, kepoi_name, kepid, err)
            failed += 1

    return (successed_saved, failed)
