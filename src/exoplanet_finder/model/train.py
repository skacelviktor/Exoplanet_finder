"""Train the ExoplanetCNN, evaluate it, and keep the best model.

Training uses ``BCEWithLogitsLoss`` with a class weight for planets (there
are fewer of them), the AdamW optimizer and a cosine learning-rate schedule.
After every epoch the model is evaluated on the validation set. The epoch
with the highest validation F1 is saved, and training stops when F1 hasn't
improved for ``PATIENCE`` epochs. The test set is never used here.

The inputs of the model are built by ``make_inputs()``: the channels scaled
with ``scale_by_std()`` and the extra numbers in the order ``X_EXTRA_ORDER``.
"""

import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.nn import BCEWithLogitsLoss

from exoplanet_finder.dataset.scaling import scale_by_std

X_EXTRA_ORDER = ("flag_odd", "flag_even", "flag_secondary", "log_std")
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-6
WEIGHT_DECAY = 0.01
BATCH_SIZE = 32
MAX_EPOCHS = 100
PATIENCE = 5


def make_inputs(data: dict, rows: np.ndarray) -> dict[str, torch.Tensor]:
    """Build the model's inputs for some rows of the dataset.

    Args:
        data: The dict from ``load_dataset()``.
        rows: Row numbers to use, e.g. one part of the split.

    Returns:
        ``{"x_seq": (N, 3, n_bins), "x_extra": (N, 4), "y": (N,)}``, all
        float32 tensors on the CPU. ``x_seq`` is ``scale_by_std()`` of the
        channels; ``x_extra`` is the 3 flags followed by ``log_std``
        (``X_EXTRA_ORDER``); ``y`` is the label (1.0 = planet).
    """
    x_seq, log_std = scale_by_std(data["channels"][rows])
    flags = data["flags"][rows]
    x_extra = np.concat([flags, log_std[:, None]], axis=1)

    y = data["label"][rows]

    x_seq = torch.tensor(x_seq, dtype=torch.float32, device="cpu")
    x_extra = torch.tensor(x_extra, dtype=torch.float32, device="cpu")
    y = torch.tensor(y, dtype=torch.float32, device="cpu")

    return {"x_seq": x_seq, "x_extra": x_extra, "y": y}


def positive_weight(label: np.ndarray) -> float:
    """Class weight for planets: number of non-planets / number of planets.

    Passed to ``BCEWithLogitsLoss(pos_weight=...)`` so that, in total,
    mistakes on planets (the rarer class) count as much as mistakes on
    non-planets. Compute it from the training labels only.

    Args:
        label: (N,) 1 = planet, 0 = not planet.

    Returns:
        The weight, e.g. about 1.76 when 36% are planets.

    Raises:
        ValueError: If there are no planets (the weight would be infinite).
    """
    n_planets = int((label == 1).sum())

    if n_planets == 0:
        raise ValueError(
            "No planets (label 1) in the labels, so the class weight would be infinite; "
            "check that these are the training labels."
        )

    pos_weight = (len(label) - n_planets) / n_planets

    return pos_weight


def _accuracy(probabilities: torch.Tensor, y: torch.Tensor, threshold: float) -> float:
    """Share of examples whose prediction (probability >= threshold) equals the label."""
    predictions = (probabilities.view(-1) >= threshold).float()
    return (predictions == y.view(-1)).float().mean().item()


def _precision_recall_f1(
    probabilities: torch.Tensor, y: torch.Tensor, threshold: float
) -> tuple[float, float, float]:
    """Precision, recall and F1 of the class "planet" at the given threshold.

    ``eps`` keeps 0 / 0 (nothing predicted as planet, or no planets) at 0.0
    instead of NaN; elsewhere it changes the result by about 1e-8.
    """
    predictions = (probabilities.view(-1) >= threshold).float()
    targets = y.view(-1).float()

    # true positives, false positives, false negatives
    tp = ((predictions == 1) & (targets == 1)).sum().float()
    fp = ((predictions == 1) & (targets == 0)).sum().float()
    fn = ((predictions == 0) & (targets == 1)).sum().float()

    eps = 1e-8

    precision = (tp / (tp + fp + eps)).item()
    recall = (tp / (tp + fn + eps)).item()
    f1 = 2 * precision * recall / (precision + recall + eps)

    return (precision, recall, f1)


def _pr_auc(probabilities: torch.Tensor, y: torch.Tensor) -> float:
    """Area under the precision-recall curve (average precision); needs no threshold."""
    probabilities_np = probabilities.view(-1).detach().cpu().numpy()
    targets_np = y.view(-1).detach().cpu().numpy()

    return average_precision_score(targets_np, probabilities_np)


def evaluate(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    threshold: float = 0.5,
    pos_weight: float = 1.0,
    device: str = "cpu",
) -> dict[str, float]:
    """Score the model on one set of examples.

    Puts the model in evaluation mode (``model.eval()``, so dropout is off
    and BatchNorm uses its stored averages) and runs it without gradients
    (``torch.no_grad()``). A KOI counts as "planet" when
    ``sigmoid(logit) >= threshold``.

    Args:
        model: The model.
        inputs: From ``make_inputs()``.
        threshold: Probability from which a prediction counts as planet.
        pos_weight: Class weight used in the loss (the same as in training).
        device: Where to run the model, e.g. ``"cuda"``.

    Returns:
        ``loss`` (weighted BCE on the logits, averaged over the examples),
        ``accuracy``, ``precision``, ``recall``, ``f1`` and ``pr_auc``
        (average precision, which needs no threshold). Precision and F1 are
        0.0 when nothing is predicted as a planet. All values are plain
        Python floats (``float(...)`` of numpy / torch results), so a
        checkpoint holding them loads with ``torch.load``'s safe default.
    """
    model.eval().to(device)

    x_seq = inputs["x_seq"].to(device)
    x_extra = inputs["x_extra"].to(device)
    y = inputs["y"].to(device)

    loss_function = BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )

    with torch.no_grad():
        logits = model(x_seq, x_extra)

        probabilities = torch.sigmoid(logits)

        loss = loss_function(logits, y)

        accuracy = _accuracy(probabilities, y, threshold)

        precision, recall, f1 = _precision_recall_f1(probabilities, y, threshold)

        pr_auc = _pr_auc(probabilities, y)

    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(pr_auc),
    }


def train(
    model: nn.Module,
    train_inputs: dict[str, torch.Tensor],
    val_inputs: dict[str, torch.Tensor],
    checkpoint_path: str | Path,
    *,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    min_lr: float = MIN_LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    seed: int = 0,
    settings: dict | None = None,
    device: str = "cpu",
) -> list[dict]:
    """Train the model and save the epoch with the best validation F1.

    Steps:
        1. ``torch.manual_seed(seed)``. The loss is ``BCEWithLogitsLoss``
           with ``pos_weight = positive_weight(training labels)``, the
           optimizer is ``AdamW(lr, weight_decay)`` and the schedule is
           ``CosineAnnealingLR(T_max=max_epochs, eta_min=min_lr)``, stepped
           once at the end of each epoch.
        2. Each epoch: ``model.train()``, go through the training examples
           in a new random order (from a ``torch.Generator`` seeded with
           ``seed``) in batches of ``batch_size`` and update the weights;
           then ``evaluate()`` on the validation set with the same
           ``pos_weight``.
        3. If validation F1 is higher than in every earlier epoch (the first
           epoch always counts), save ``{"model_state", "epoch",
           "val_metrics", "settings"}`` to ``checkpoint_path`` with
           ``torch.save``.
        4. Stop when F1 hasn't improved for ``patience`` epochs in a row, or
           after ``max_epochs``. Then load the saved best weights back into
           ``model``.

    Args:
        model: The model to train (changed in place).
        train_inputs: From ``make_inputs()`` for the training rows.
        val_inputs: From ``make_inputs()`` for the validation rows.
        checkpoint_path: Where the best model is saved (its folder is created
            if missing).
        max_epochs: Upper limit on epochs (also the cosine schedule length).
        patience: Epochs without a better F1 before stopping.
        batch_size: Examples per weight update.
        lr: Starting learning rate.
        min_lr: Learning rate at the end of the cosine schedule.
        weight_decay: AdamW weight decay.
        seed: Random seed for dropout and the order of examples, so a rerun
            gives the same training.
        settings: Extra values stored as given in the checkpoint, e.g.
            ``n_bins``, ``n_durations`` and ``X_EXTRA_ORDER``.
        device: Where to train, e.g. ``"cuda"``.

    Returns:
        One dict per epoch: ``epoch`` (starting at 1), ``lr`` (the learning
        rate used in that epoch), ``train_loss`` (average loss of the
        epoch's batches) and the validation metrics of ``evaluate()`` with
        the prefix ``val_`` (e.g. ``val_f1``).
    """
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)

    pos_weight = float(positive_weight(train_inputs["y"].cpu().numpy()))

    model.train().to(device)

    train_x_seq = train_inputs["x_seq"].to(device)
    train_x_extra = train_inputs["x_extra"].to(device)
    train_y = train_inputs["y"].to(device)

    n_samples = train_inputs["y"].shape[0]

    loss_function = BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=min_lr
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    best_f1 = 0.0
    epochs_without_improvement = 0

    history: list[dict] = []

    n_batches = math.ceil(n_samples / batch_size)

    for epoch in range(max_epochs):
        model.train()

        order = torch.randperm(n_samples, generator=generator)

        total_loss = 0.0

        for start in range(0, n_samples, batch_size):
            batch_rows = order[start : start + batch_size]

            x_seq = train_x_seq[batch_rows]
            x_extra = train_x_extra[batch_rows]
            y = train_y[batch_rows]

            optimizer.zero_grad()
            logits = model(x_seq, x_extra).view(-1)
            loss = loss_function(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        val_metrics = evaluate(model, val_inputs, pos_weight=pos_weight, device=device)

        if epoch == 0 or val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0

            checkpoint = {
                "model_state": model.state_dict(),
                "epoch": epoch + 1,
                "val_metrics": val_metrics,
                "settings": settings,
            }

            torch.save(checkpoint, checkpoint_path)
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch + 1,
                "lr": scheduler.get_last_lr()[0],
                "train_loss": total_loss / n_batches,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "val_pr_auc": val_metrics["pr_auc"],
            }
        )
        scheduler.step()

        if epochs_without_improvement >= patience:
            break

    if Path(checkpoint_path).exists():
        best_checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(best_checkpoint["model_state"])

    return history
