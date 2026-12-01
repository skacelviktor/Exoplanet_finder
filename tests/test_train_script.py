"""Tests for scripts/train.py.

The script is loaded from its file and run on the CPU for 2 epochs on a small
fake dataset and split in pytest's temporary folder: 90 KOIs, every third a
planet with a dip, split 60 / 15 / 15.
"""

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from exoplanet_finder.dataset.build import append_example
from exoplanet_finder.dataset.split import save_split
from exoplanet_finder.model.cnn import CONV_DROPOUT, DENSE_DROPOUT
from exoplanet_finder.model.train import FINETUNE_EPOCHS, FINETUNE_LEARNING_RATE, X_EXTRA_ORDER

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


def run(files, out, *extra, script=None):
    """Run the script with outputs in folders that don't exist yet; return their paths."""
    h5_path, split_path = files
    checkpoint_path = out / "checkpoints" / "best.pt"
    save_path = out / "models" / "model.pt"
    (script or load_script()).main([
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
    assert checkpoint["settings"] == {
        "n_bins": N_BINS,
        "n_durations": 2.0,
        "x_extra_order": X_EXTRA_ORDER,
        "conv_dropout": CONV_DROPOUT,
        "dense_dropout": DENSE_DROPOUT,
    }
    assert 1 <= checkpoint["epoch"] <= 2 + FINETUNE_EPOCHS
    for name, tensor in weights.items():
        assert torch.equal(tensor, checkpoint["model_state"][name]), name


def test_prints_the_epochs_the_best_epoch_and_the_test_scores(tmp_path, files, capsys):
    # Act
    run(files, tmp_path / "out")

    # Assert: 2 main epochs, then the low-learning-rate phase.
    out = capsys.readouterr().out
    assert "Best epoch:" in out and f"of {2 + FINETUNE_EPOCHS}" in out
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


def test_new_options_default_to_the_agreed_values():
    # Act
    script = load_script()
    args = script.parse_args([])
    off = script.parse_args(["--no-bn-recalibration"])

    # Assert
    assert args.conv_dropout == pytest.approx(CONV_DROPOUT)
    assert args.dense_dropout == pytest.approx(DENSE_DROPOUT)
    assert args.finetune_epochs == FINETUNE_EPOCHS
    assert args.finetune_lr == pytest.approx(FINETUNE_LEARNING_RATE)
    assert args.bn_recalibration is True and off.bn_recalibration is False


def test_new_options_reach_the_model_and_the_training(tmp_path, files, monkeypatch):
    # Arrange: record what the script passes to ExoplanetCNN and train().
    script = load_script()
    passed = {"model": [], "train": []}

    def recording(name, real):
        def wrapper(*args, **kwargs):
            passed[name].append(inspect.signature(real).bind(*args, **kwargs).arguments)
            return real(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(script, "ExoplanetCNN", recording("model", script.ExoplanetCNN))
    monkeypatch.setattr(script, "train", recording("train", script.train))

    # Act
    checkpoint_path, _ = run(
        files, tmp_path / "out",
        "--conv-dropout", "0.1", "--dense-dropout", "0.4",
        "--finetune-epochs", "1", "--finetune-lr", "1e-4", "--no-bn-recalibration",
        script=script,
    )

    # Assert
    model_args, train_args = passed["model"][0], passed["train"][0]
    assert model_args["conv_dropout"] == pytest.approx(0.1)
    assert model_args["dense_dropout"] == pytest.approx(0.4)
    assert train_args["finetune_epochs"] == 1
    assert train_args["finetune_lr"] == pytest.approx(1e-4)
    assert train_args["bn_recalibration"] is False
    settings = torch.load(checkpoint_path)["settings"]
    assert settings["conv_dropout"] == pytest.approx(0.1)
    assert settings["dense_dropout"] == pytest.approx(0.4)
