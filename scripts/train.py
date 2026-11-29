"""Train the ExoplanetCNN on the built dataset and score it on the test set.

Loads the dataset and the fixed split made by scripts/make_split.py, trains
with early stopping on the validation part (the best epoch by validation F1
is kept in the checkpoint), saves the model, then prints the training history
and that model's scores on the test part.

Run from the project root:
    uv run python scripts/train.py
    uv run python scripts/train.py --max-epochs 20 --device cpu
"""

import argparse
from pathlib import Path

import torch

from exoplanet_finder.dataset.load import load_dataset
from exoplanet_finder.dataset.split import indices_for, load_split
from exoplanet_finder.model.cnn import ExoplanetCNN
from exoplanet_finder.model.train import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    MIN_LEARNING_RATE,
    PATIENCE,
    WEIGHT_DECAY,
    X_EXTRA_ORDER,
    evaluate,
    make_inputs,
    positive_weight,
    train,
)
from exoplanet_finder.paths import DATA_DIR

DEFAULT_DATASET_PATH = DATA_DIR / "dataset" / "dataset.h5"
DEFAULT_SPLIT_PATH = DATA_DIR / "dataset" / "split.json"
DEFAULT_CHECKPOINT_PATH = DATA_DIR / "checkpoints" / "best_model.pt"
DEFAULT_SAVE_PATH = DATA_DIR / "models" / "best_model.pt"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_THRESHOLD = 0.5


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options.

    Args:
        argv: The arguments without the program name; None means ``sys.argv``.

    Returns:
        The options; dashes become underscores (``--max-epochs`` ->
        ``args.max_epochs``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-path",
        default=str(DEFAULT_DATASET_PATH),
        help="the built HDF5 dataset file",
        type=str,
    )
    parser.add_argument(
        "--split-path",
        default=str(DEFAULT_SPLIT_PATH),
        help="the split file made by scripts/make_split.py (JSON)",
        type=str,
    )
    parser.add_argument(
        "--save-path",
        default=str(DEFAULT_SAVE_PATH),
        help="where to save the trained model's weights",
        type=str,
    )
    parser.add_argument(
        "--checkpoint-path",
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="where to save the best epoch (weights, epoch, validation metrics, settings)",
        type=str,
    )
    parser.add_argument(
        "--max-epochs",
        default=MAX_EPOCHS,
        help="upper limit on epochs (also the length of the cosine schedule)",
        type=int,
    )
    parser.add_argument(
        "--patience",
        default=PATIENCE,
        help="epochs without a better validation F1 before stopping",
        type=int,
    )
    parser.add_argument(
        "--batch-size",
        default=BATCH_SIZE,
        help="examples per weight update",
        type=int,
    )
    parser.add_argument(
        "--lr",
        default=LEARNING_RATE,
        help="starting learning rate",
        type=float,
    )
    parser.add_argument(
        "--min-lr",
        default=MIN_LEARNING_RATE,
        help="learning rate at the end of the cosine schedule",
        type=float,
    )
    parser.add_argument(
        "--weight-decay",
        default=WEIGHT_DECAY,
        help="AdamW weight decay",
        type=float,
    )
    parser.add_argument(
        "--seed",
        default=0,
        help="random seed for the starting weights, dropout and the order of examples",
        type=int,
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="where to train: cuda or cpu (default: cuda when available)",
        type=str,
    )
    parser.add_argument(
        "--threshold",
        default=DEFAULT_THRESHOLD,
        help="probability from which a KOI counts as planet on the test set",
        type=float,
    )
    return parser.parse_args(argv)


def summary(train_history: list[dict], test_metrics: dict[str, float]) -> None:
    """Print one row per epoch, the best epoch and the test-set scores.

    Args:
        train_history: From ``train()``, one dict per epoch.
        test_metrics: From ``evaluate()`` on the test part.
    """
    print(
        f"{'epoch':>5}  {'lr':>7}  {'train loss':>10}  {'val loss':>8}  {'accuracy':>8}  "
        f"{'precision':>9}  {'recall':>6}  {'F1':>5}  {'PR-AUC':>6}"
    )
    for row in train_history:
        print(
            f"{row['epoch']:>5}  {row['lr']:>7.1e}  {row['train_loss']:>10.4f}  "
            f"{row['val_loss']:>8.4f}  {row['val_accuracy']:>8.3f}  {row['val_precision']:>9.3f}  "
            f"{row['val_recall']:>6.3f}  {row['val_f1']:>5.3f}  {row['val_pr_auc']:>6.3f}"
        )

    best = max(train_history, key=lambda row: row["val_f1"])
    print(
        f"\nBest epoch: {best['epoch']} of {len(train_history)} "
        f"(validation F1 {best['val_f1']:.3f})"
    )
    print("Test set:   " + ", ".join(f"{name} {value:.3f}" for name, value in test_metrics.items()))


def main(argv: list[str] | None = None) -> None:
    """Train, save the best model, score it on the test set and print a summary.

    Args:
        argv: The arguments without the program name; None means ``sys.argv``.
    """
    args = parse_args(argv)

    dataset = load_dataset(args.dataset_path)

    split = load_split(args.split_path)

    rows_by_part = indices_for(split, dataset["kepoi_name"])

    train_inputs = make_inputs(dataset, rows_by_part["train"])
    val_inputs = make_inputs(dataset, rows_by_part["validation"])
    test_inputs = make_inputs(dataset, rows_by_part["test"])

    # Seed before creating the model: its starting weights are random too.
    torch.manual_seed(args.seed)
    model = ExoplanetCNN()

    settings = {
        "n_bins": dataset["n_bins"],
        "n_durations": dataset["n_durations"],
        "x_extra_order": X_EXTRA_ORDER,
    }

    print(
        f"Training on {args.device}: {len(train_inputs['y'])} training and "
        f"{len(val_inputs['y'])} validation KOIs, at most {args.max_epochs} epochs ..."
    )

    train_history = train(
        model,
        train_inputs,
        val_inputs,
        checkpoint_path=args.checkpoint_path,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        settings=settings,
        device=args.device,
    )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)

    pos_weight = positive_weight(train_inputs["y"].numpy())

    test_metrics = evaluate(
        model,
        test_inputs,
        threshold=args.threshold,
        pos_weight=pos_weight,
        device=args.device,
    )

    summary(train_history, test_metrics)
    print(f"\nCheckpoint:    {args.checkpoint_path}\nModel weights: {save_path}")


if __name__ == "__main__":
    main()
