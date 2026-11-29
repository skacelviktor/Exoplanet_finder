"""Tests for scripts/make_split.py.

The script is loaded from its file and run on a small fake dataset in
pytest's temporary folder: 100 stars, 120 KOIs, about 36% planets, and two
rows with negative flux near the start, so that mixing up the row numbers of
the full and the filtered data would shift every later name.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from exoplanet_finder.dataset.build import append_example

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_split.py"
N_BINS = 8
NEGATIVE = {"K00002.01", "K00005.01"}


def load_script():
    spec = importlib.util.spec_from_file_location("make_split", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def dataset(tmp_path):
    """Write the fake dataset; return (h5 path, {kepoi_name: kepid})."""
    rng = np.random.default_rng(0)
    h5_path = tmp_path / "dataset.h5"
    star_of = {}
    number = 0
    for star in range(100):
        for _ in range(2 if star % 5 == 0 else 1):
            number += 1
            name = f"K{number:05d}.01"
            star_of[name] = 1000 + star
            channels = np.full((3, N_BINS), 0.99)
            if name in NEGATIVE:
                channels[2, 3] = -0.2
            label = int(rng.random() < 0.36)
            append_example(h5_path, name, 1000 + star, label, np.zeros(3), channels, N_BINS, 2.0)
    return h5_path, star_of


def run(tmp_path, h5_path):
    split_path = tmp_path / "split.json"
    load_script().main(["--dataset-path", str(h5_path), "--split-path", str(split_path)])
    return json.loads(split_path.read_text())


def test_dropped_kois_are_not_in_the_split_and_every_other_koi_is_once(tmp_path, dataset):
    # Arrange
    h5_path, star_of = dataset

    # Act
    split = run(tmp_path, h5_path)

    # Assert
    saved = [name for names in split.values() for name in names]
    assert not NEGATIVE & set(saved)
    assert sorted(saved) == sorted(set(star_of) - NEGATIVE)


def test_no_star_is_in_two_parts(tmp_path, dataset):
    # Arrange
    h5_path, star_of = dataset

    # Act
    split = run(tmp_path, h5_path)

    # Assert
    stars = {part: {star_of[name] for name in names} for part, names in split.items()}
    assert not stars["train"] & stars["validation"]
    assert not stars["train"] & stars["test"]
    assert not stars["validation"] & stars["test"]


def test_prints_a_summary(tmp_path, dataset, capsys):
    # Arrange
    h5_path, _ = dataset

    # Act
    run(tmp_path, h5_path)

    # Assert
    out = capsys.readouterr().out
    assert "dropped 2 KOIs with negative flux: K00002.01, K00005.01" in out
    assert "stars in more than one part: 0" in out
    for part in ("train", "validation", "test"):
        assert part in out


def test_refuses_to_replace_an_existing_split(tmp_path, dataset):
    # Arrange
    h5_path, _ = dataset
    run(tmp_path, h5_path)

    # Act / Assert
    with pytest.raises(FileExistsError):
        run(tmp_path, h5_path)


def test_rows_to_names_gives_plain_lists_for_json():
    # Arrange
    script = load_script()
    kepoi_name = np.array(["K1", "K2", "K3"])

    # Act
    names = script.rows_to_names({"train": np.array([0, 2]), "test": np.array([1])}, kepoi_name)

    # Assert
    assert names == {"train": ["K1", "K3"], "test": ["K2"]}
    assert all(isinstance(value, list) for value in names.values())
    json.dumps(names)  # raises if anything is still a numpy array
