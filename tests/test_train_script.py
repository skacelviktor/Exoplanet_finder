"""Tests for scripts/train.py.

The script is loaded from its file and run on the CPU for 2 epochs on a small
fake dataset and split in pytest's temporary folder: 90 KOIs, every third a
planet with a dip, split 60 / 15 / 15.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from exoplanet_finder.dataset.build import append_example
from exoplanet_finder.dataset.split import save_split
from exoplanet_finder.model.train import X_EXTRA_ORDER

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
N_BINS = 100


def load_script():
    spec = importlib.util.spec_from_file_location("train_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def files(tmp_path):
    """Write the fake dataset and its split; return (h5 path, split path)."""
    rng = np.random.default_rng(0)
    h5_path = tmp_path / "dataset.h5"
    names = []
    for i in range(90):
        name = f"K{i + 1:05d}.01"
        label = int(i % 3 == 0)
        channels = 1.0 + 1e-3 * rng.standard_normal((3, N_BINS))
        if label:
            channels[:, 40:60] -= 0.01
        append_example(h5_path, name, 1000 + i, label, np.zeros(3), channels, N_BINS, 2.0)
        names.append(name)
    split_path = tmp_path / "split.json"
    save_split(split_path, {"train": names[:60], "validation": names[60:75], "test": names[75:]})
    return h5_path, split_path


def run(files, out, *extra):
    """Run the script with outputs in folders that don't exist yet; return their paths."""
    h5_path, split_path = files
    checkpoint_path = out / "checkpoints" / "best.pt"
    save_path = out / "models" / "model.pt"
    load_script().main([
        "--dataset-path", str(h5_path), "--split-path", str(split_path),
        "--checkpoint-path", str(checkpoint_path), "--save-path", str(save_path),
        "--max-epochs", "2", "--device", "cpu", *extra,
    ])
    return checkpoint_path, save_path


def test_saves_the_checkpoint_and_the_model_into_new_folders(tmp_path, files):
    # Act
    checkpoint_path, save_path = run(files, tmp_path / "out")

    # Assert: both load with torch.load's safe default and hold the same weights.
    checkpoint = torch.load(checkpoint_path)
    weights = torch.load(save_path)
    assert checkpoint["settings"] == {"n_bins": N_BINS, "n_durations": 2.0, "x_extra_order": X_EXTRA_ORDER}
    assert checkpoint["epoch"] in (1, 2)
    for name, tensor in weights.items():
        assert torch.equal(tensor, checkpoint["model_state"][name]), name


def test_prints_the_epochs_the_best_epoch_and_the_test_scores(tmp_path, files, capsys):
    # Act
    run(files, tmp_path / "out")

    # Assert
    out = capsys.readouterr().out
    assert "Best epoch:" in out and "of 2" in out
    assert "Test set:" in out and "f1" in out and "pr_auc" in out


def test_same_seed_gives_the_same_model(tmp_path, files):
    # Act: the starting weights must come from the seed too.
    _, first = run(files, tmp_path / "a", "--seed", "3")
    _, second = run(files, tmp_path / "b", "--seed", "3")

    # Assert
    first_weights, second_weights = torch.load(first), torch.load(second)
    for name, tensor in first_weights.items():
        assert torch.equal(tensor, second_weights[name]), name


def test_threshold_and_options_with_dashes_are_read():
    # Act
    args = load_script().parse_args(["--threshold", "0.4", "--max-epochs", "7", "--min-lr", "1e-5"])

    # Assert
    assert args.threshold == pytest.approx(0.4)
    assert args.max_epochs == 7 and args.min_lr == pytest.approx(1e-5)
