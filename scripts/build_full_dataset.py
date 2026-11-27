"""Build the full training dataset from every CONFIRMED and FALSE POSITIVE KOI.

Loads the KOI table, selects the training KOIs with
``select_training_kois()``, builds each KOI's CNN input with
``build_dataset()`` into ``data/dataset/dataset.h5`` (failures go to
``data/dataset/failures.csv``), gives the logged failures one more try with
``retry_failures()``, and prints a summary.

The first run downloads every star's light curve, which takes days. Keep the
WSL terminal open and Windows sleep off. If the run stops for any reason, run
the same command again: ``build_dataset()`` redoes the last saved row and
skips every KOI that is already saved. There is deliberately no ``--fresh``
option, so a typo can't delete days of work.

Run from the project root:

    uv run python scripts/build_full_dataset.py
    uv run python scripts/build_full_dataset.py --n-bins 100 --n-durations 2
"""

import argparse
import time

from build_subset import summarize

from exoplanet_finder.data_preparation.transform_units import hours_to_days
from exoplanet_finder.dataset.build import (
    build_dataset,
    retry_failures,
    select_training_kois,
)
from exoplanet_finder.download_data.download import load_from_api
from exoplanet_finder.paths import DATA_DIR, KOI_TABLE_PATH, LIGHT_CURVES_DIR

DEFAULT_N_BINS = 100
DEFAULT_N_DURATIONS = 2.0

DATASET_DIR = DATA_DIR / "dataset"
H5_PATH = DATASET_DIR / "dataset.h5"
LOG_PATH = DATASET_DIR / "failures.csv"

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
KOI_QUERY = (
    "select kepid, kepoi_name, kepler_name, koi_disposition, koi_fpflag_ss, "
    "koi_period, koi_time0bk, koi_duration, koi_depth from cumulative"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        argv: Arguments to parse; None means the real command line.

    Returns:
        The options ``n_bins`` and ``n_durations`` (defaults: the final
        settings, 100 and 2.0).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--n-bins", type=int, default=DEFAULT_N_BINS, help="bins per channel"
    )
    parser.add_argument(
        "--n-durations",
        type=float,
        default=DEFAULT_N_DURATIONS,
        help="window width in transit durations",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build (or continue building) the full dataset, then print a summary.

    Args:
        argv: Command-line arguments; None means the real command line.
    """
    args = parse_args(argv)

    table = load_from_api(TAP_URL, KOI_QUERY, KOI_TABLE_PATH)
    all_kois = table.assign(koi_duration_days=hours_to_days(table["koi_duration"]))
    kois = select_training_kois(table)

    print(
        f"Full dataset: {len(kois)} KOIs on {kois['kepid'].nunique()} stars, "
        f"n_bins={args.n_bins}, n_durations={args.n_durations}"
    )

    start = time.perf_counter()
    saved, failed = build_dataset(
        kois,
        all_kois,
        H5_PATH,
        LOG_PATH,
        LIGHT_CURVES_DIR,
        args.n_bins,
        args.n_durations,
    )
    _print_pass("main pass", saved, failed, time.perf_counter() - start)

    start = time.perf_counter()
    retry_saved, retry_failed = retry_failures(
        kois,
        all_kois,
        H5_PATH,
        LOG_PATH,
        LIGHT_CURVES_DIR,
        args.n_bins,
        args.n_durations,
    )
    _print_pass("retry pass", retry_saved, retry_failed, time.perf_counter() - start)

    summarize(H5_PATH, LOG_PATH)


def _print_pass(name: str, saved: int, failed: int, seconds: float) -> None:
    """Print how one pass went: KOIs saved and failed, and the time it took.

    Args:
        name: Which pass, e.g. ``"main pass"``.
        saved: KOIs saved in this pass.
        failed: KOIs that failed (and were logged) in this pass.
        seconds: How long the pass took. Shown in hours from one hour up.
    """
    duration = f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds:.0f} s"
    per_koi = seconds / max(saved + failed, 1)
    print(
        f"{name}: saved {saved}, failed {failed}, took {duration} ({per_koi:.1f} s per KOI)"
    )


if __name__ == "__main__":
    main()
