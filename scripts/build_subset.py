"""Build a small random subset of the training dataset to test the pipeline.

Picks a random sample of training KOIs (CONFIRMED and FALSE POSITIVE) with a
fixed seed, builds their CNN input with ``build_dataset()``, and prints a
short summary of the resulting file. Light curves go to the normal
``LIGHT_CURVES_DIR``, so these downloads also count toward the full run.

Run from the project root:

    uv run python scripts/build_subset.py            # build, or continue a stopped run
    uv run python scripts/build_subset.py --fresh    # delete the subset files first
    uv run python scripts/build_subset.py --size 100 --seed 1 --n-bins 100 --n-durations 2

``build_dataset()`` skips KOIs that are already saved, so use ``--fresh``
after changing the pipeline: otherwise old rows stay in the file.
"""

import argparse
import time
from pathlib import Path

import h5py
import pandas as pd

from exoplanet_finder.data_preparation.transform_units import hours_to_days
from exoplanet_finder.dataset.build import build_dataset, select_training_kois
from exoplanet_finder.download_data.download import load_from_api
from exoplanet_finder.paths import DATA_DIR, KOI_TABLE_PATH, LIGHT_CURVES_DIR

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
KOI_QUERY = (
    "select kepid, kepoi_name, kepler_name, koi_disposition, koi_fpflag_ss, "
    "koi_period, koi_time0bk, koi_duration, koi_depth from cumulative"
)

SUBSET_DIR = DATA_DIR / "subset"
H5_PATH = SUBSET_DIR / "dataset_subset.h5"
LOG_PATH = SUBSET_DIR / "failures_subset.csv"

DEFAULT_SIZE = 50
DEFAULT_SEED = 0
DEFAULT_N_BINS = 100
DEFAULT_N_DURATIONS = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        argv: Arguments to parse; None means the real command line.

    Returns:
        The options: ``size``, ``seed``, ``n_bins``, ``n_durations``, ``fresh``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="number of KOIs")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed for the sample")
    parser.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS, help="bins per channel")
    parser.add_argument(
        "--n-durations", type=float, default=DEFAULT_N_DURATIONS,
        help="window width in transit durations",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help=f"delete {H5_PATH.name} and {LOG_PATH.name} before building",
    )
    return parser.parse_args(argv)


def summarize(h5_path: Path, log_path: Path) -> None:
    """Print what the subset file holds and which KOIs failed.

    Args:
        h5_path: The subset HDF5 dataset file.
        log_path: The subset failure log.
    """
    if not h5_path.exists():
        print("file: no rows saved yet")
    else:
        _summarize_file(h5_path)
    if log_path.exists():
        failures = pd.read_csv(log_path)
        print(f"logged failures: {len(failures)}")
        print(failures["error_type"].value_counts().to_string())
        print(failures[["kepoi_name", "error_type", "message"]].head(10).to_string(index=False, max_colwidth=80))
    else:
        print("logged failures: 0")


def _summarize_file(h5_path: Path) -> None:
    """Print row count, labels, duplicates, settings and filled channels."""
    with h5py.File(h5_path, "r") as f:
        names = list(f["kepoi_name"].asstr()[()])
        labels = f["label"][()]
        flags = f["flags"][()]
        settings = dict(f.attrs)
    print(
        f"file: {len(names)} rows ({int(labels.sum())} planets, {int((labels == 0).sum())} not), "
        f"duplicates: {len(names) - len(set(names))}, settings: "
        f"n_bins={settings['n_bins']}, n_durations={settings['n_durations']}"
    )
    print("filled channels (odd, even, secondary):", flags.sum(axis=0).astype(int).tolist())


def main(argv: list[str] | None = None) -> None:
    """Build the subset dataset and print a summary."""
    args = parse_args(argv)
    if args.fresh:
        for path in (H5_PATH, LOG_PATH):
            path.unlink(missing_ok=True)

    table = load_from_api(TAP_URL, KOI_QUERY, KOI_TABLE_PATH)
    all_kois = table.assign(koi_duration_days=hours_to_days(table["koi_duration"]))
    kois = select_training_kois(table).sample(args.size, random_state=args.seed)
    print(
        f"subset: {len(kois)} KOIs on {kois['kepid'].nunique()} stars "
        f"(seed {args.seed}), n_bins={args.n_bins}, n_durations={args.n_durations}"
    )

    start = time.perf_counter()
    saved, failed = build_dataset(
        kois, all_kois, H5_PATH, LOG_PATH, LIGHT_CURVES_DIR, args.n_bins, args.n_durations
    )
    took = time.perf_counter() - start
    print(f"this run: saved {saved}, failed {failed}, {took:.0f} s ({took / max(saved + failed, 1):.1f} s per KOI)")
    summarize(H5_PATH, LOG_PATH)


if __name__ == "__main__":
    main()
