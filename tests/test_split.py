"""Tests for exoplanet_finder.dataset.split."""

import numpy as np
import pytest

from exoplanet_finder.dataset.split import (
    PARTS,
    indices_for,
    load_split,
    save_split,
    split_by_star,
)


def make_examples(n_stars=600, seed=0):
    """Fake KOIs: most stars have 1 KOI, some 2 or 3; about 36% are planets."""
    rng = np.random.default_rng(seed)
    kois_per_star = rng.choice([1, 2, 3], size=n_stars, p=[0.8, 0.15, 0.05])
    kepid = np.repeat(np.arange(1000, 1000 + n_stars), kois_per_star)
    label = (rng.random(len(kepid)) < 0.36).astype(np.int8)
    return kepid, label


# --------------------------------------------------------- split_by_star()


def test_every_row_lands_in_exactly_one_part():
    # Arrange
    kepid, label = make_examples()

    # Act
    parts = split_by_star(kepid, label)

    # Assert
    assert set(parts) == set(PARTS)
    everything = np.concatenate([parts[p] for p in PARTS])
    assert sorted(everything.tolist()) == list(range(len(kepid)))
    for p in PARTS:
        assert parts[p].tolist() == sorted(parts[p].tolist())


def test_no_star_is_in_two_parts():
    # Arrange
    kepid, label = make_examples()

    # Act
    parts = split_by_star(kepid, label)

    # Assert
    stars = {p: set(kepid[parts[p]].tolist()) for p in PARTS}
    assert not stars["train"] & stars["validation"]
    assert not stars["train"] & stars["test"]
    assert not stars["validation"] & stars["test"]


def test_parts_are_about_70_15_15_with_a_similar_planet_share():
    # Arrange
    kepid, label = make_examples()

    # Act
    parts = split_by_star(kepid, label)

    # Assert
    n = len(label)
    for part, share in (("train", 0.70), ("validation", 0.15), ("test", 0.15)):
        assert abs(len(parts[part]) / n - share) < 0.02
        assert abs(label[parts[part]].mean() - label.mean()) < 0.03


def test_same_seed_gives_the_same_split_and_another_seed_a_different_one():
    # Arrange
    kepid, label = make_examples()

    # Act
    first, again, other = (split_by_star(kepid, label, seed=s) for s in (0, 0, 1))

    # Assert
    assert all(np.array_equal(first[p], again[p]) for p in PARTS)
    assert not np.array_equal(first["test"], other["test"])


# ------------------------------------------- save_split(), load_split()


def test_save_and_load_round_trip(tmp_path):
    # Arrange
    path = tmp_path / "split.json"
    names = {"train": ["K00001.01", "K00002.01"], "validation": ["K00003.01"], "test": ["K00004.01"]}

    # Act
    save_split(path, names)

    # Assert
    assert load_split(path) == names


def test_save_creates_the_folder(tmp_path):
    # Arrange
    path = tmp_path / "new_folder" / "split.json"

    # Act
    save_split(path, {"train": ["K1"], "validation": ["K2"], "test": ["K3"]})

    # Assert
    assert path.is_file()


def test_save_refuses_to_overwrite_unless_asked(tmp_path):
    # Arrange: once the test set has been used, it must not change by accident.
    path = tmp_path / "split.json"
    first = {"train": ["K1"], "validation": ["K2"], "test": ["K3"]}
    second = {"train": ["K9"], "validation": ["K8"], "test": ["K7"]}
    save_split(path, first)

    # Act / Assert
    with pytest.raises(FileExistsError):
        save_split(path, second)
    assert load_split(path) == first
    save_split(path, second, overwrite=True)
    assert load_split(path) == second


# --------------------------------------------------------- indices_for()


def test_indices_for_maps_saved_names_back_to_rows():
    # Arrange: the rows are in a different order than when the split was made.
    kepoi_name = np.array(["K3", "K1", "K4", "K2"])
    split = {"train": ["K1", "K2"], "validation": ["K3"], "test": ["K4"]}

    # Act
    rows = indices_for(split, kepoi_name)

    # Assert
    assert rows["train"].tolist() == [1, 3]
    assert rows["validation"].tolist() == [0]
    assert rows["test"].tolist() == [2]


def test_indices_for_names_a_koi_that_is_not_in_the_data():
    # Arrange
    split = {"train": ["K1", "K99"], "validation": [], "test": []}

    # Act / Assert
    with pytest.raises(KeyError, match="K99"):
        indices_for(split, np.array(["K1", "K2"]))


def test_load_split_names_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="no_such_split.json"):
        load_split(tmp_path / "no_such_split.json")
