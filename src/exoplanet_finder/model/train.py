"""Train the ExoplanetCNN, evaluate it, and keep the best model.

Training uses ``BCEWithLogitsLoss`` with a class weight for planets (there
are fewer of them), the AdamW optimizer and a cosine learning-rate schedule.
After every epoch the BatchNorm averages are recomputed with dropout off
(``recalibrate_batchnorm()``) and the model is evaluated on the validation
set. The epoch with the highest validation F1 is saved, and the main loop
stops when F1 hasn't improved for ``PATIENCE`` epochs. A short phase at a
low learning rate (``FINETUNE_EPOCHS`` at ``FINETUNE_LEARNING_RATE``) then
continues from the best epoch; one of its epochs is kept only if it beats
the best F1. The test set is never used here.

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
FINETUNE_EPOCHS = 5
FINETUNE_LEARNING_RATE = MIN_LEARNING_RATE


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


def _train_one_epoch(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    generator: torch.Generator,
) -> float:
    """Go once through the examples in a new random order and update the weights.

    Puts the model in training mode (``model.train()``), draws the order with
    ``torch.randperm(n, generator=generator)`` and, for each batch of
    ``batch_size`` rows in that order (the last one may be smaller):
    ``optimizer.zero_grad()``, logits ``model(x_seq, x_extra).view(-1)``,
    ``loss_function(logits, y)``, ``backward()``, ``optimizer.step()``.

    Args:
        model: The model (changed in place).
        inputs: ``{"x_seq", "x_extra", "y"}`` from ``make_inputs()``, already
            on the model's device.
        loss_function: E.g. ``BCEWithLogitsLoss(pos_weight=...)``.
        optimizer: Updates the model's weights.
        batch_size: Examples per weight update.
        generator: Source of the random order; the same seed gives the same
            order.

    Returns:
        The average of the batch losses (their sum / number of batches), as a
        Python float.
    """
    model.train()

    n_samples = inputs["y"].shape[0]

    order = torch.randperm(n_samples, generator=generator, device=generator.device)

    total_loss = 0.0

    n_batches = math.ceil(n_samples / batch_size)

    for start in range(0, n_samples, batch_size):
        batch_rows = order[start : start + batch_size]

        x_seq = inputs["x_seq"][batch_rows]
        x_extra = inputs["x_extra"][batch_rows]
        y = inputs["y"][batch_rows]

        optimizer.zero_grad()
        logits = model(x_seq, x_extra).view(-1)
        loss = loss_function(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / n_batches


def recalibrate_batchnorm(
    model: nn.Module, inputs: dict[str, torch.Tensor], device: str = "cpu"
) -> None:
    """Recompute every BatchNorm layer's running mean and variance with dropout off.

    In training mode BatchNorm collects its running averages while dropout is
    on, but evaluation runs with dropout off, so the values reaching
    BatchNorm differ from what it averaged (variance shift). This fixes the
    averages:

        1. ``model.eval()`` (dropout off), then for each ``nn.BatchNorm1d``:
           ``reset_running_stats()``, ``momentum = None`` (a plain average
           instead of a moving one) and ``.train()`` (so it collects
           statistics).
        2. One forward pass over all the given examples at once, inside
           ``torch.no_grad()`` and
           ``torch.backends.cudnn.flags(enabled=False)``. One pass gives the
           exact mean and variance. cuDNN (NVIDIA's convolution library,
           used on the GPU) needed over 3 GB for about 3,000 or more KOIs at
           once on the GTX 1650 (4 GB); PyTorch's own convolution code
           needs about 90 MB for all 5,302 training KOIs. On the CPU the
           flag changes nothing.
        3. Restore each BatchNorm layer's previous ``momentum`` and leave the
           whole model in evaluation mode.

    The weights don't change; only the running mean, running variance and
    ``num_batches_tracked`` of the BatchNorm layers do.

    Args:
        model: The model (changed in place).
        inputs: From ``make_inputs()``; use the training rows (validation or
            test rows would leak into the model).
        device: Where to run the model, e.g. ``"cuda"``.
    """
    model.eval().to(device)

    momentum_by_name = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            momentum_by_name[name] = module.momentum
            module.reset_running_stats()
            module.momentum = None
            module.train()

    # The output isn't needed: the pass only fills the BatchNorm statistics.
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
        model(inputs["x_seq"].to(device), inputs["x_extra"].to(device))

    for name, module in model.named_modules():
        if name in momentum_by_name:
            module.momentum = momentum_by_name[name]

    model.eval()


def _history_row(
    epoch: int, lr: float, train_loss: float, val_metrics: dict[str, float]
) -> dict:
    """One row of ``train()``'s history (see its Returns)."""
    return {
        "epoch": epoch,
        "lr": lr,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_pr_auc": val_metrics["pr_auc"],
    }


def _save_checkpoint(
    path: str | Path,
    model: nn.Module,
    epoch: int,
    val_metrics: dict[str, float],
    settings: dict | None,
) -> None:
    """Save ``{"model_state", "epoch", "val_metrics", "settings"}`` with ``torch.save``."""
    checkpoint = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "val_metrics": val_metrics,
        "settings": settings,
    }
    torch.save(checkpoint, path)


def _load_weights(model: nn.Module, path: str | Path, device: str) -> None:
    """Load the weights of a checkpoint from ``_save_checkpoint()`` into ``model``."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])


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
    finetune_epochs: int = FINETUNE_EPOCHS,
    finetune_lr: float = FINETUNE_LEARNING_RATE,
    bn_recalibration: bool = True,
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
        2. Each epoch: ``_train_one_epoch()`` on the training examples (its
           order comes from one ``torch.Generator`` seeded with ``seed``,
           used for the whole training); then, if ``bn_recalibration``,
           ``recalibrate_batchnorm()`` on the training examples; then
           ``evaluate()`` on the validation set with the same ``pos_weight``.
        3. If validation F1 is higher than in every earlier epoch (the first
           epoch always counts), save ``{"model_state", "epoch",
           "val_metrics", "settings"}`` to ``checkpoint_path`` with
           ``torch.save``.
        4. Stop the main loop when F1 hasn't improved for ``patience`` epochs
           in a row, or after ``max_epochs``. Then load the saved best
           weights back into ``model``.
        5. Low-learning-rate phase (skipped when ``finetune_epochs`` is 0):
           a new ``AdamW(finetune_lr, weight_decay)`` (the old optimizer's
           averages belong to the last epoch, not the best one) and no
           schedule. Run ``finetune_epochs`` epochs as in step 2, each
           checked as in step 3 against the best F1 so far; no early
           stopping inside the phase. Epoch numbers continue after the last
           main epoch. At the end load the saved best weights again.

    Args:
        model: The model to train (changed in place).
        train_inputs: From ``make_inputs()`` for the training rows.
        val_inputs: From ``make_inputs()`` for the validation rows.
        checkpoint_path: Where the best model is saved (its folder is created
            if missing).
        max_epochs: Upper limit on main-loop epochs (also the cosine
            schedule length).
        patience: Epochs without a better F1 before the main loop stops.
        batch_size: Examples per weight update.
        lr: Starting learning rate.
        min_lr: Learning rate at the end of the cosine schedule.
        weight_decay: AdamW weight decay (main loop and phase).
        finetune_epochs: Epochs of the low-learning-rate phase (0 = no phase).
        finetune_lr: Learning rate of the phase.
        bn_recalibration: Recompute the BatchNorm averages with dropout off
            before each validation check.
        seed: Random seed for dropout and the order of examples, so a rerun
            gives the same training.
        settings: Extra values stored as given in the checkpoint, e.g.
            ``n_bins``, ``n_durations``, ``X_EXTRA_ORDER`` and the dropout
            rates.
        device: Where to train, e.g. ``"cuda"``.

    Returns:
        One dict per epoch (main loop, then phase): ``epoch`` (starting at
        1), ``lr`` (the learning rate used in that epoch), ``train_loss``
        (from ``_train_one_epoch()``) and the validation metrics of
        ``evaluate()`` with the prefix ``val_`` (e.g. ``val_f1``).
    """
    # Step 1: loss, optimizer, schedule and the generator for the order
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)

    pos_weight = float(positive_weight(train_inputs["y"].cpu().numpy()))

    model.train().to(device)

    train_inputs = {name: tensor.to(device) for name, tensor in train_inputs.items()}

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

    # Steps 2-4: main loop with early stopping
    for epoch in range(max_epochs):
        train_loss = _train_one_epoch(
            model, train_inputs, loss_function, optimizer, batch_size, generator
        )

        if bn_recalibration:
            recalibrate_batchnorm(model, train_inputs, device)

        val_metrics = evaluate(model, val_inputs, pos_weight=pos_weight, device=device)

        if epoch == 0 or val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0
            _save_checkpoint(checkpoint_path, model, epoch + 1, val_metrics, settings)
        else:
            epochs_without_improvement += 1

        history.append(
            _history_row(
                epoch + 1, float(scheduler.get_last_lr()[0]), train_loss, val_metrics
            )
        )
        scheduler.step()

        if epochs_without_improvement >= patience:
            break

    # Step 5: low-learning-rate phase, starting from the best epoch's weights
    if Path(checkpoint_path).exists():
        _load_weights(model, checkpoint_path, device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=finetune_lr, weight_decay=weight_decay
    )

    n_main_epochs = len(history)

    for phase_epoch in range(finetune_epochs):
        epoch_number = n_main_epochs + phase_epoch + 1

        train_loss = _train_one_epoch(
            model, train_inputs, loss_function, optimizer, batch_size, generator
        )

        if bn_recalibration:
            recalibrate_batchnorm(model, train_inputs, device)

        val_metrics = evaluate(model, val_inputs, pos_weight=pos_weight, device=device)

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            _save_checkpoint(
                checkpoint_path, model, epoch_number, val_metrics, settings
            )

        history.append(_history_row(epoch_number, finetune_lr, train_loss, val_metrics))

    # Keep the best epoch's weights
    if Path(checkpoint_path).exists():
        _load_weights(model, checkpoint_path, device)

    return history
