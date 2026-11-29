"""Split the dataset into train / validation / test so that no star is in two parts.

KOIs of the same star share one light curve. If one of them were in the
training set and another in the test set, the model could score well partly
by recognising the star, so the split keeps each star's KOIs together.

The data is cut into ``N_FOLDS`` equal parts (folds) of about 5% each with
scikit-learn's ``StratifiedGroupKFold``, which keeps every star in one fold
and the planet share about the same in every fold. Folds are then combined:
3 for test, 3 for validation and the other 14 for training, which gives
about 70 / 15 / 15.

The split is saved by KOI name (not by row number), so it stays valid even if
the rows of the dataset file change order.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

PARTS = ("train", "validation", "test")
N_FOLDS = 20
TEST_FOLDS = (0, 1, 2)
VALIDATION_FOLDS = (3, 4, 5)


def split_by_star(
    kepid: np.ndarray, label: np.ndarray, seed: int = 0
) -> dict[str, np.ndarray]:
    """Split rows into train / validation / test, keeping each star in one part.

    Uses ``StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True,
    random_state=seed)`` with ``y=label`` and ``groups=kepid``. Rows of
    folds ``TEST_FOLDS`` go to test, of ``VALIDATION_FOLDS`` to validation,
    and of all other folds to train.

    Args:
        kepid: (N,) the star of each row.
        label: (N,) 1 = planet, 0 = not planet.
        seed: Random seed. The same seed always gives the same split.

    Returns:
        ``{"train": rows, "validation": rows, "test": rows}``: the row
        numbers of each part, in ascending order. Every row is in exactly
        one part.
    """
    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    train_rows: list[np.ndarray] = []
    validation_rows: list[np.ndarray] = []
    test_rows: list[np.ndarray] = []

    for fold_number, (_, fold_rows) in enumerate(
        folds.split(np.zeros(len(label)), y=label, groups=kepid)
    ):
        if fold_number in TEST_FOLDS:
            test_rows.append(fold_rows)
        elif fold_number in VALIDATION_FOLDS:
            validation_rows.append(fold_rows)
        else:
            train_rows.append(fold_rows)

    return {
        "train": np.sort(np.concatenate(train_rows))
        if train_rows
        else np.array([], dtype=np.intp),
        "validation": np.sort(np.concatenate(validation_rows))
        if validation_rows
        else np.array([], dtype=np.intp),
        "test": np.sort(np.concatenate(test_rows))
        if test_rows
        else np.array([], dtype=np.intp),
    }


def save_split(
    path: str | Path, names: dict[str, list[str]], overwrite: bool = False
) -> None:
    """Save the KOI names of each part to a JSON file.

    Creates the file's folder if needed. Refuses to replace an existing
    file unless ``overwrite`` is True, because the test set must never
    change by accident once it has been used.

    Args:
        path: The JSON file, e.g. ``data/dataset/split.json``.
        names: ``{"train": [...], "validation": [...], "test": [...]}``.
        overwrite: Replace an existing file.

    Raises:
        FileExistsError: If the file exists and ``overwrite`` is False.
    """
    path = Path(path)
    if path.is_file() and not overwrite:
        raise FileExistsError(f"Split file already exists: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(names, f, indent=2)


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Read a split saved by ``save_split()``.

    Args:
        path: The JSON file.

    Returns:
        ``{"train": [...], "validation": [...], "test": [...]}`` KOI names.

    Raises:
        FileNotFoundError: If there is no file at ``path``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Split file not found: {path}. Make it first with scripts/make_split.py."
        )

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def indices_for(
    split: dict[str, list[str]], kepoi_name: np.ndarray
) -> dict[str, np.ndarray]:
    """Turn a saved split (KOI names) into row numbers of the current data.

    Args:
        split: KOI names per part, from ``load_split()``.
        kepoi_name: (N,) the KOI name of each row of the current data.

    Returns:
        The row numbers of each part's KOIs, in ascending order.

    Raises:
        KeyError: If a KOI in the split is not in the data; the message
            names it. That usually means the split belongs to another
            dataset file.
    """
    row_of_name = {str(name): row for row, name in enumerate(kepoi_name)}

    rows_by_part: dict[str, np.ndarray] = {}
    for part, names in split.items():
        rows = []
        for name in names:
            if name not in row_of_name:
                raise KeyError(
                    f"KOI {name!r} from the split is not in the dataset; "
                    "the split probably belongs to another dataset file."
                )
            rows.append(row_of_name[name])

        rows_by_part[part] = np.sort(np.array(rows, dtype=np.intp))

    return rows_by_part
