"""Tests for exoplanet_finder.model.train (small fake data, on the CPU)."""

import math

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from exoplanet_finder.dataset.scaling import scale_by_std
from exoplanet_finder.model.cnn import ExoplanetCNN
from exoplanet_finder.model.train import (
    FINETUNE_EPOCHS,
    FINETUNE_LEARNING_RATE,
    MIN_LEARNING_RATE,
    X_EXTRA_ORDER,
    _train_one_epoch,
    evaluate,
    make_inputs,
    positive_weight,
    recalibrate_batchnorm,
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


class RecordingModel(nn.Module):
    """A fake model with one logit w for every KOI; remembers each batch's row numbers (x_extra[:, 0])."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.batches = []
        self.modes = []

    def forward(self, x_seq, x_extra):
        self.batches.append(x_extra[:, 0].long().tolist())
        self.modes.append(self.training)
        return self.w + 0 * x_extra[:, 0]


def numbered_inputs(n, n_planets):
    """eval_inputs() with the first n_planets rows as planets and each row's number in x_extra[:, 0]."""
    inputs = eval_inputs([1.0] * n_planets + [0.0] * (n - n_planets))
    inputs["x_extra"][:, 0] = torch.arange(n, dtype=torch.float32)
    return inputs


def one_epoch(model, inputs, lr, loss_function=None, seed=0):
    """Run _train_one_epoch with plain SGD and batches of 32."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_function = loss_function or nn.BCEWithLogitsLoss()
    return _train_one_epoch(model, inputs, loss_function, optimizer, 32, torch.Generator().manual_seed(seed))


def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]


def inputs_reaching_batchnorm(model, inputs):
    """What reaches each BatchNorm layer in evaluation mode (dropout off), in order."""
    seen = []
    hooks = [layer.register_forward_hook(lambda layer, args, out: seen.append(args[0])) for layer in bn_layers(model)]
    model.eval()
    with torch.no_grad():
        model(inputs["x_seq"], inputs["x_extra"])
    for hook in hooks:
        hook.remove()
    return seen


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


# ------------------------------------------------------ _train_one_epoch()


def test_train_one_epoch_uses_every_example_once_in_shuffled_batches():
    # Arrange: 70 rows in batches of 32 -> 32, 32, 6.
    model = RecordingModel()

    # Act
    one_epoch(model, numbered_inputs(70, 20), lr=0.0)

    # Assert
    rows = [row for batch in model.batches for row in batch]
    assert [len(batch) for batch in model.batches] == [32, 32, 6]
    assert sorted(rows) == list(range(70)) and rows != list(range(70))
    assert all(model.modes)


def test_train_one_epoch_takes_its_order_from_the_generator():
    def batches(seed):
        model = RecordingModel()
        one_epoch(model, numbered_inputs(70, 20), lr=0.0, seed=seed)
        return model.batches

    assert batches(0) == batches(0)
    assert batches(0) != batches(1)


def test_train_one_epoch_returns_the_average_of_the_batch_losses():
    # Arrange: a learning rate of 0 keeps every logit at 0, so a planet's loss is
    # pos_weight * log(2) and a non-planet's is log(2).
    model = RecordingModel()
    inputs = numbered_inputs(70, 20)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.5))

    # Act
    loss = one_epoch(model, inputs, lr=0.0, loss_function=loss_function)

    # Assert: the 6-row batch counts as much as each 32-row batch.
    per_koi = torch.where(inputs["y"] == 1, 2.5 * math.log(2), math.log(2))
    expected = np.mean([per_koi[batch].mean().item() for batch in model.batches])
    assert type(loss) is float
    assert loss == pytest.approx(expected, rel=1e-5)


def test_train_one_epoch_updates_the_weights():
    # Arrange: 16 planets in 64 rows and no class weight, so the shared logit should go down.
    model = RecordingModel()

    # Act
    one_epoch(model, numbered_inputs(64, 16), lr=1.0)

    # Assert
    assert model.w.item() < 0


# -------------------------------------------------- recalibrate_batchnorm()


def test_recalibrate_batchnorm_uses_the_statistics_seen_with_dropout_off():
    # Arrange: strong dropout makes the averages collected in training mode clearly off.
    train_inputs, _ = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN(conv_dropout=0.5, dense_dropout=0.5).train()
    with torch.no_grad():
        for _ in range(10):
            model(train_inputs["x_seq"], train_inputs["x_extra"])
    stale = [layer.running_var.clone() for layer in bn_layers(model)]

    # Act
    recalibrate_batchnorm(model, train_inputs)

    # Assert: each layer's averages are the mean and variance of what reaches it.
    seen = inputs_reaching_batchnorm(model, train_inputs)
    assert len(seen) == 4
    for layer, values in zip(bn_layers(model), seen):
        torch.testing.assert_close(layer.running_mean, values.mean(dim=(0, 2)), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(layer.running_var, values.var(dim=(0, 2)), rtol=1e-3, atol=1e-3)
    changed = [not torch.allclose(old, layer.running_var, rtol=1e-2) for old, layer in zip(stale, bn_layers(model))]
    assert all(changed[1:])


def test_recalibrate_batchnorm_makes_one_pass_without_gradients_or_cudnn():
    # Arrange: record the state at each forward call.
    train_inputs, _ = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN()
    calls = []
    model.register_forward_pre_hook(
        lambda module, args: calls.append((len(args[0]), torch.is_grad_enabled(), torch.backends.cudnn.enabled))
    )

    # Act
    recalibrate_batchnorm(model, train_inputs)

    # Assert: all 160 training rows at once, no gradients, cuDNN off (switched back on afterwards).
    assert calls == [(160, False, False)]
    assert torch.backends.cudnn.enabled


def test_recalibrate_batchnorm_changes_only_the_running_statistics():
    # Arrange
    train_inputs, _ = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN().train()
    weights = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Act
    recalibrate_batchnorm(model, train_inputs)

    # Assert: weights untouched, no gradients, evaluation mode, momentum back to 0.1.
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, weights[name]), name
        assert parameter.grad is None, name
    assert not any(m.training for m in model.modules())
    assert all(layer.momentum == pytest.approx(0.1) for layer in bn_layers(model))


# ----------------------------------------------------------------- train()


def test_finetune_defaults():
    assert FINETUNE_EPOCHS == 5
    assert FINETUNE_LEARNING_RATE == MIN_LEARNING_RATE


def test_training_learns_an_easy_task(tmp_path):
    # Arrange: planets have an obvious dip.
    train_inputs, val_inputs = split_inputs(fake_data())
    torch.manual_seed(0)

    # Act
    history = train(
        ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=15, patience=15, finetune_epochs=0
    )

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
    history = train(
        ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=40, patience=3, finetune_epochs=0
    )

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
    history = train(
        ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt", max_epochs=10, patience=10, finetune_epochs=0
    )

    # Assert: starts at 1e-3, never rises, ends close to the minimum (2.5e-5 in epoch 10).
    lrs = [row["lr"] for row in history]
    assert len(lrs) == 10
    assert lrs[0] == pytest.approx(1e-3)
    assert all(later < earlier for earlier, later in zip(lrs, lrs[1:]))
    assert lrs[-1] < 1e-4


@pytest.mark.parametrize("bn_recalibration", [True, False])
def test_train_recalibrates_batchnorm_only_when_asked(tmp_path, bn_recalibration):
    # Arrange
    train_inputs, val_inputs = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN()

    # Act
    train(
        model, train_inputs, val_inputs, tmp_path / "best.pt",
        max_epochs=3, patience=3, finetune_epochs=0, bn_recalibration=bn_recalibration,
    )
    after_training = [layer.running_var.clone() for layer in bn_layers(model)]
    recalibrate_batchnorm(model, train_inputs)

    # Assert: with recalibration, the kept model already has the recalibrated averages.
    unchanged = all(
        torch.allclose(old, layer.running_var, rtol=1e-5, atol=1e-7)
        for old, layer in zip(after_training, bn_layers(model))
    )
    assert unchanged == bn_recalibration


# ------------------------------------------------- low-learning-rate phase


def test_finetune_phase_adds_epochs_at_its_own_learning_rate(tmp_path):
    # Arrange: pure noise, so the main loop stops early.
    train_inputs, val_inputs = split_inputs(fake_data(separable=False))
    torch.manual_seed(0)

    # Act
    history = train(
        ExoplanetCNN(), train_inputs, val_inputs, tmp_path / "best.pt",
        max_epochs=40, patience=3, finetune_epochs=2, finetune_lr=1e-4,
    )

    # Assert: the main loop still stops `patience` epochs after its best epoch; 2 phase epochs follow.
    main, phase = history[:-2], history[-2:]
    best_main = max(main, key=lambda row: row["val_f1"])["epoch"]
    assert len(main) == best_main + 3
    assert [row["epoch"] for row in history] == list(range(1, len(history) + 1))
    assert [row["lr"] for row in phase] == [pytest.approx(1e-4)] * 2
    assert all(row["lr"] > 1e-4 for row in main)


def test_finetune_phase_starts_from_the_best_epoch_and_runs_all_its_epochs(tmp_path):
    # Arrange: pure noise, so the last main epoch differs from the best one.
    train_inputs, val_inputs = split_inputs(fake_data(separable=False))
    torch.manual_seed(0)
    path = tmp_path / "best.pt"

    # Act: a learning rate of 0 keeps the weights the phase starts from.
    history = train(
        ExoplanetCNN(), train_inputs, val_inputs, path,
        max_epochs=40, patience=3, finetune_epochs=4, finetune_lr=0.0,
    )

    # Assert: all 4 phase epochs run (more than `patience`) and score exactly like the best epoch ...
    main, phase = history[:-4], history[-4:]
    best = max(main, key=lambda row: row["val_f1"])
    assert len(main) == best["epoch"] + 3
    for row in phase:
        assert row["val_loss"] == pytest.approx(best["val_loss"], rel=1e-5)
        assert row["val_f1"] == pytest.approx(best["val_f1"])
    assert main[-1]["val_loss"] != pytest.approx(best["val_loss"], rel=1e-5)
    # ... and an F1 that is only equal doesn't replace the saved best epoch.
    assert torch.load(path)["epoch"] == best["epoch"]


def test_finetune_phase_keeps_an_epoch_that_beats_the_best(tmp_path):
    # Arrange: one main epoch at a tiny learning rate leaves the model poor; the phase learns fast.
    train_inputs, val_inputs = split_inputs(fake_data())
    torch.manual_seed(0)
    model = ExoplanetCNN()
    path = tmp_path / "best.pt"

    # Act
    history = train(
        model, train_inputs, val_inputs, path,
        max_epochs=1, lr=1e-6, finetune_epochs=5, finetune_lr=1e-2,
    )

    # Assert: the best epoch is in the phase, it was saved, and the model ends with its weights.
    best = max(history, key=lambda row: row["val_f1"])
    saved = torch.load(path)
    assert len(history) == 6
    assert best["epoch"] > 1 and best["val_f1"] > history[0]["val_f1"]
    assert saved["epoch"] == best["epoch"]
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved["model_state"][name]), name
