"""Make the fixed train / validation / test split of the built dataset, by star.

Loads the dataset file, drops the examples whose flux goes below zero
(``has_negative_flux()``), splits the rest with ``split_by_star()`` so that
no star is in two parts, saves the KOI names of each part with
``save_split()``, and prints a summary of the parts.

The split is meant to be made once: ``save_split()`` refuses to overwrite an
existing file, so the test set can't change by accident.

Run from the project root:

    uv run python scripts/make_split.py
    uv run python scripts/make_split.py --dataset-path data/dataset/dataset.h5 --split-path data/dataset/split.json
"""

import argparse

import numpy as np

from exoplanet_finder.dataset.load import has_negative_flux, load_dataset
from exoplanet_finder.dataset.split import PARTS, save_split, split_by_star
from exoplanet_finder.paths import DATA_DIR

DEFAULT_DATASET_PATH = DATA_DIR / "dataset" / "dataset.h5"
DEFAULT_SPLIT_PATH = DATA_DIR / "dataset" / "split.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        argv: Arguments to parse; None means the real command line.

    Returns:
        The options ``dataset_path`` (the built HDF5 file) and
        ``split_path`` (where the split JSON goes).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-path",
        default=str(DEFAULT_DATASET_PATH),
        help="the built HDF5 dataset file",
    )
    parser.add_argument(
        "--split-path",
        default=str(DEFAULT_SPLIT_PATH),
        help="where to save the split (JSON)",
    )
    return parser.parse_args(argv)


def drop_rows(dataset: dict, drop: np.ndarray) -> dict:
    """Return a copy of the dataset without the rows marked in ``drop``.

    Args:
        dataset: The dict from ``load_dataset()``.
        drop: (N,) boolean array, True for rows to remove.

    Returns:
        A new dict. Array entries keep only the other rows, in the same
        order; other entries (``n_bins``, ``n_durations``) are unchanged.
    """
    keep = ~drop
    return {
        key: value[keep] if isinstance(value, np.ndarray) else value
        for key, value in dataset.items()
    }


def rows_to_names(
    rows_by_part: dict[str, np.ndarray], kepoi_name: np.ndarray
) -> dict[str, list[str]]:
    """Turn each part's row numbers into KOI names.

    The row numbers must come from the same data as ``kepoi_name``: after
    dropping rows, pass the names of the rows that were kept.

    Args:
        rows_by_part: Row numbers per part, from ``split_by_star()``.
        kepoi_name: (N,) the KOI name of each row of that same data.

    Returns:
        KOI names per part, as plain lists of ``str`` (JSON can't store
        numpy arrays).
    """
    return {part: kepoi_name[rows].tolist() for part, rows in rows_by_part.items()}


def summarize_split(
    clean: dict, rows_by_part: dict[str, np.ndarray], dropped_names: list[str]
) -> None:
    """Print what was dropped and what each part contains.

    For each part: KOIs, its share of all KOIs, stars, and the planet share.
    Last, how many stars ended up in more than one part, which must be 0.

    Args:
        clean: The dataset without the dropped rows (what was split).
        rows_by_part: Row numbers per part of ``clean``.
        dropped_names: KOIs removed before splitting.
    """
    if dropped_names:
        print(f"dropped {len(dropped_names)} KOIs with negative flux: {', '.join(dropped_names)}")

    total = sum(len(rows) for rows in rows_by_part.values())
    print(f"{'part':<11}{'KOIs':>7}{'share':>8}{'stars':>8}{'planets':>9}")
    for part in PARTS:
        rows = rows_by_part[part]
        stars = len(np.unique(clean["kepid"][rows]))
        planet_share = clean["label"][rows].mean() if len(rows) else 0.0
        print(f"{part:<11}{len(rows):>7}{len(rows) / total:>8.1%}{stars:>8}{planet_share:>9.1%}")

    train, validation, test = (set(clean["kepid"][rows_by_part[p]].tolist()) for p in PARTS)
    shared = (train & validation) | (train & test) | (validation & test)
    print(f"stars in more than one part: {len(shared)}")


def main(argv: list[str] | None = None) -> None:
    """Make the split, save it, and print a summary.

    Args:
        argv: Command-line arguments; None means the real command line.
    """
    args = parse_args(argv)

    dataset = load_dataset(args.dataset_path)
    negative = has_negative_flux(dataset["channels"])
    clean = drop_rows(dataset, negative)

    rows_by_part = split_by_star(clean["kepid"], clean["label"])
    names_by_part = rows_to_names(rows_by_part, clean["kepoi_name"])
    save_split(args.split_path, names_by_part)

    summarize_split(clean, rows_by_part, dataset["kepoi_name"][negative].tolist())
    print(f"saved {args.split_path}")


if __name__ == "__main__":
    main()
