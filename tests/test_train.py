"""Tests for exoplanet_finder.model.train (small fake data, on the CPU)."""

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from exoplanet_finder.dataset.scaling import scale_by_std
from exoplanet_finder.model.cnn import ExoplanetCNN
from exoplanet_finder.model.train import (
    X_EXTRA_ORDER,
    evaluate,
    make_inputs,
    positive_weight,
    train,
)

N_BINS = 100


def fake_data(n=240, separable=True, seed=0):
    """Fake load_dataset() dict; with separable=True planets get a 1% dip in the middle."""
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.36).astype(np.int8)
    channels = 1.0 + 1e-3 * rng.standard_normal((n, 3, N_BINS))
    if separable:
        channels[label == 1, :, 25:75] -= 0.01
    flags = np.zeros((n, 3), dtype=np.float32)
    flags[::17, 2] = 1.0
    return {
        "channels": channels.astype(np.float32),
        "flags": flags,
        "label": label,
        "kepid": np.arange(n),
        "kepoi_name": np.array([f"K{i:05d}.01" for i in range(n)]),
        "n_bins": N_BINS,
        "n_durations": 2.0,
    }


def split_inputs(data):
    """First two thirds of the rows for training, the rest for validation."""
    rows = np.arange(len(data["label"]))
    cut = 2 * len(rows) // 3
    return make_inputs(data, rows[:cut]), make_inputs(data, rows[cut:])


def eval_inputs(y):
    n = len(y)
    return {
        "x_seq": torch.zeros(n, 3, N_BINS),
        "x_extra": torch.zeros(n, 4),
        "y": torch.tensor(y, dtype=torch.float32),
    }


class FixedLogits(nn.Module):
    """A fake model that always returns the given logits and remembers how it was called."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)
        self.dummy = nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, x_seq, x_extra):
        self.calls.append({"training": self.training, "grad": torch.is_grad_enabled()})
        return self.logits + 0 * self.dummy


# ---------------------------------------------------------- make_inputs()


def test_make_inputs_scales_channels_and_puts_flags_before_log_std():
    # Arrange
    data = fake_data(30)
    rows = np.array([3, 0, 17])

    # Act
    inputs = make_inputs(data, rows)

    # Assert
    scaled, log_std = scale_by_std(data["channels"][rows])
    assert set(inputs) == {"x_seq", "x_extra", "y"}
    assert all(t.dtype == torch.float32 for t in inputs.values())
    assert inputs["x_seq"].shape == (3, 3, N_BINS) and inputs["x_extra"].shape == (3, 4)
    np.testing.assert_allclose(inputs["x_seq"].numpy(), scaled, rtol=1e-5)
    np.testing.assert_array_equal(inputs["x_extra"][:, :3].numpy(), data["flags"][rows])
    np.testing.assert_allclose(inputs["x_extra"][:, 3].numpy(), log_std, rtol=1e-5)
    assert inputs["y"].tolist() == data["label"][rows].tolist()
    assert X_EXTRA_ORDER == ("flag_odd", "flag_even", "flag_secondary", "log_std")


# ------------------------------------------------------ positive_weight()


def test_positive_weight_is_non_planets_over_planets():
    assert positive_weight(np.array([1, 0, 0, 0])) == pytest.approx(3.0)
    assert positive_weight(np.array([1, 1, 0, 0, 0, 0, 0], dtype=np.int8)) == pytest.approx(2.5)


def test_positive_weight_needs_at_least_one_planet():
    with pytest.raises(ValueError):
        positive_weight(np.array([0, 0, 0]))


# -------------------------------------------------------------- evaluate()


def test_evaluate_counts_precision_recall_f1_and_accuracy():
    # Arrange: predictions [planet, not, planet, not] for truth [1, 1, 0, 0].
    logits = [2.0, -1.0, 1.0, -3.0]
    y = [1.0, 1.0, 0.0, 0.0]

    # Act
    metrics = evaluate(FixedLogits(logits), eval_inputs(y))

    # Assert
    assert set(metrics) == {"loss", "accuracy", "precision", "recall", "f1", "pr_auc"}
    assert all(type(value) is float for value in metrics.values())
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["pr_auc"] == pytest.approx(average_precision_score(y, logits))
    expected_loss = nn.BCEWithLogitsLoss()(torch.tensor(logits), torch.tensor(y)).item()
    assert metrics["loss"] == pytest.approx(expected_loss, rel=1e-5)


def test_evaluate_uses_the_threshold_and_the_class_weight():
    # Arrange
    logits, y = [0.5, -0.5], [1.0, 0.0]
    inputs = eval_inputs(y)

    # Act: sigmoid(0.5) = 0.62, so a threshold of 0.7 calls nothing a planet.
    default = evaluate(FixedLogits(logits), inputs)
    strict = evaluate(FixedLogits(logits), inputs, threshold=0.7)
    weighted = evaluate(FixedLogits(logits), inputs, pos_weight=3.0)

    # Assert
    assert default["f1"] == pytest.approx(1.0)
    assert strict["recall"] == 0.0 and strict["precision"] == 0.0 and strict["f1"] == 0.0
    weighted_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0))
    expected = weighted_loss(torch.tensor(logits), torch.tensor(y)).item()
    assert weighted["loss"] == pytest.approx(expected, rel=1e-5)


def test_evaluate_runs_in_eval_mode_without_gradients():
    # Arrange
    model = FixedLogits([1.0, -1.0]).train()

    # Act
    evaluate(model, eval_inputs([1.0, 0.0]))

    # Assert
    assert model.calls and all(not c["training"] and not c["grad"] for c in model.calls)


# ----------------------------------------------------------------- train()


def test_training_learns_an_easy_task(tmp_path):
    # Arrange: planets have an obvious dip.
    train_inputs, val_inputs = split_inputs(fake_data())
    torch.manual_seed(0)

    # Act
    history = train(ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=15, patience=15)

    # Assert
    assert [row["epoch"] for row in history] == list(range(1, 16))
    assert {"lr", "train_loss", "val_loss", "val_f1", "val_precision", "val_pr_auc"} <= set(history[0])
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert max(row["val_f1"] for row in history) > 0.9


def test_early_stopping_ends_training_when_nothing_can_be_learned(tmp_path):
    # Arrange: no dip, so the labels are pure noise.
    train_inputs, val_inputs = split_inputs(fake_data(separable=False))
    torch.manual_seed(0)

    # Act
    history = train(ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=40, patience=3)

    # Assert: stops exactly `patience` epochs after the (first) best epoch.
    best_epoch = max(history, key=lambda row: row["val_f1"])["epoch"]
    assert len(history) < 40
    assert len(history) == best_epoch + 3


def test_checkpoint_holds_the_best_epoch_and_the_model_ends_with_its_weights(tmp_path):
    # Arrange
    train_inputs, val_inputs = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN()
    path = tmp_path / "best.pt"
    settings = {"n_bins": N_BINS, "n_durations": 2.0, "x_extra_order": X_EXTRA_ORDER}

    # Act
    history = train(model, train_inputs, val_inputs, path, max_epochs=8, patience=8, settings=settings)

    # Assert: loads with torch.load's safe default (weights_only=True).
    saved = torch.load(path)
    best = max(history, key=lambda row: row["val_f1"])
    assert saved["epoch"] == best["epoch"]
    assert saved["val_metrics"]["f1"] == pytest.approx(best["val_f1"])
    assert saved["settings"] == settings
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved["model_state"][name]), name


def test_same_seed_gives_the_same_training(tmp_path):
    # Arrange
    train_inputs, val_inputs = split_inputs(fake_data())

    # Act
    runs = []
    for i in range(2):
        torch.manual_seed(123)
        model = ExoplanetCNN()
        runs.append(train(model, train_inputs, val_inputs, tmp_path / f"{i}.pt", max_epochs=3, patience=3, seed=7))

    # Assert
    assert [row["train_loss"] for row in runs[0]] == [row["train_loss"] for row in runs[1]]


def test_learning_rate_follows_the_cosine_schedule(tmp_path):
    # Arrange
    train_inputs, val_inputs = split_inputs(fake_data(120))
    torch.manual_seed(0)

    # Act
    history = train(ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=10, patience=10)

    # Assert: starts at 1e-3, never rises, ends close to the minimum (2.5e-5 in epoch 10).
    lrs = [row["lr"] for row in history]
    assert len(lrs) == 10
    assert lrs[0] == pytest.approx(1e-3)
    assert all(later < earlier for earlier, later in zip(lrs, lrs[1:]))
    assert lrs[-1] < 1e-4
