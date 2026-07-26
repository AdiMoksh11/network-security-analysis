"""
train_weighted.py

Retrains BaselineMLP with class-weighted CrossEntropyLoss to address
the severe class imbalance identified in Milestone 10's evaluation.

Why this is a separate file from train.py:
    Keeping this isolated means the original baseline checkpoint
    (models/checkpoints/baseline_mlp.pt) remains untouched, so we can
    directly compare "same architecture, unweighted loss" vs. "same
    architecture, weighted loss" - isolating the effect of this one
    change, per Milestone 11's goal.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from src.config import RANDOM_SEED
from src.dataset_torch import NetworkTrafficDataset
from src.model import BaselineMLP
from src.train import CHECKPOINTS_DIR, BATCH_SIZE, NUM_EPOCHS, set_seed, evaluate_accuracy
from src.logger import get_logger

logger = get_logger(__name__)

LEARNING_RATE: float = 0.001


def compute_weights(train_dataset: NetworkTrafficDataset, device: torch.device) -> torch.Tensor:
    """
    Computes balanced class weights from the training set's label
    distribution.

    Why "balanced" specifically:
        This is sklearn's standard heuristic: weight = n_samples /
        (n_classes * count_of_this_class). Rare classes get large
        weights, common classes get small weights, and the weights are
        scaled so the "average" class weight is roughly 1.0 - meaning
        we're not just uniformly inflating the loss, but rebalancing it.

    Args:
        train_dataset: The training dataset to compute weights from.
        device: Device to place the resulting weight tensor on (must
            match the device used for CrossEntropyLoss during training).

    Returns:
        A tensor of shape (num_classes,) containing the weight for each
        class index.
    """
    labels_numpy = train_dataset.labels.numpy()
    unique_classes = np.unique(labels_numpy)

    weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=labels_numpy
    )

    logger.info("Computed class weights:")
    for class_index, weight in zip(unique_classes, weights):
        logger.info(f"  Class {class_index}: weight = {weight:.4f}")

    return torch.tensor(weights, dtype=torch.float32).to(device)


def compute_dampened_weights(train_dataset: NetworkTrafficDataset, device: torch.device) -> torch.Tensor:
    """
    Computes class weights using square-root dampening of the standard
    "balanced" formula.

    Why dampening is needed:
        Full balanced weighting scales linearly with class rarity,
        which caused ultra-rare classes (e.g. Heartbleed, 6 training
        samples) to receive extreme weights. This destabilized
        training - the model became prone to false positives on
        common classes (observed: BENIGN precision for Bot dropped to
        4%, with 9,115 BENIGN samples misclassified as Bot).

        Taking the square root compresses the weight range: a class
        1000x rarer than average gets ~32x the weight instead of
        1000x, retaining meaningful emphasis without destabilizing
        the loss landscape.

    Args:
        train_dataset: The training dataset to compute weights from.
        device: Device to place the resulting weight tensor on.

    Returns:
        A tensor of shape (num_classes,) containing the dampened
        weight for each class index.
    """
    labels_numpy = train_dataset.labels.numpy()
    unique_classes = np.unique(labels_numpy)

    balanced_weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=labels_numpy
    )

    dampened_weights = np.sqrt(balanced_weights)

    logger.info("Computed dampened (sqrt) class weights:")
    for class_index, weight in zip(unique_classes, dampened_weights):
        logger.info(f"  Class {class_index}: weight = {weight:.4f}")

    return torch.tensor(dampened_weights, dtype=torch.float32).to(device)


def train_dampened_weighted_model() -> None:
    """
    Identical to train_weighted_model(), except using square-root
    dampened class weights instead of full "balanced" weights.
    """
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    train_dataset = NetworkTrafficDataset("train.csv")
    test_dataset = NetworkTrafficDataset("test.csv")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = BaselineMLP(
        input_size=train_dataset.num_features,
        num_classes=train_dataset.num_classes,
    ).to(device)

    class_weights = compute_dampened_weights(train_dataset, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    logger.info(
        f"Starting dampened-weighted training: {NUM_EPOCHS} epochs, "
        f"batch_size={BATCH_SIZE}, lr={LEARNING_RATE}"
    )

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch_index, (features, labels) in enumerate(train_loader, start=1):
            features, labels = features.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_index % 1000 == 0:
                logger.info(
                    f"Epoch {epoch}/{NUM_EPOCHS} | Batch {batch_index} | "
                    f"Running avg loss: {running_loss / batch_index:.4f}"
                )

        epoch_avg_loss = running_loss / len(train_loader)
        test_accuracy = evaluate_accuracy(model, test_loader, device)

        logger.info(
            f"Epoch {epoch}/{NUM_EPOCHS} complete | "
            f"Avg train loss: {epoch_avg_loss:.4f} | "
            f"Test accuracy: {test_accuracy:.4f}"
        )

    checkpoint_path: Path = CHECKPOINTS_DIR / "dampened_weighted_mlp.pt"
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"Dampened-weighted model checkpoint saved to: {checkpoint_path}")


def train_weighted_model() -> None:
    """
    Runs the training loop identically to train.py's train_model(),
    except CrossEntropyLoss is initialized with per-class weights.
    """
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    train_dataset = NetworkTrafficDataset("train.csv")
    test_dataset = NetworkTrafficDataset("test.csv")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = BaselineMLP(
        input_size=train_dataset.num_features,
        num_classes=train_dataset.num_classes,
    ).to(device)

    class_weights = compute_weights(train_dataset, device)
    # The only substantive difference from train.py: weight= is passed here.
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    logger.info(
        f"Starting weighted training: {NUM_EPOCHS} epochs, batch_size={BATCH_SIZE}, "
        f"lr={LEARNING_RATE}"
    )

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch_index, (features, labels) in enumerate(train_loader, start=1):
            features, labels = features.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_index % 1000 == 0:
                logger.info(
                    f"Epoch {epoch}/{NUM_EPOCHS} | Batch {batch_index} | "
                    f"Running avg loss: {running_loss / batch_index:.4f}"
                )

        epoch_avg_loss = running_loss / len(train_loader)
        test_accuracy = evaluate_accuracy(model, test_loader, device)

        logger.info(
            f"Epoch {epoch}/{NUM_EPOCHS} complete | "
            f"Avg train loss: {epoch_avg_loss:.4f} | "
            f"Test accuracy: {test_accuracy:.4f}"
        )

    checkpoint_path: Path = CHECKPOINTS_DIR / "weighted_mlp.pt"
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"Weighted model checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "dampened"

    if mode == "balanced":
        train_weighted_model()
    else:
        train_dampened_weighted_model()