"""
train.py

Training loop for the baseline MLP network traffic classifier.

Why this file exists:
    This is where the model actually learns - adjusting its weights
    based on prediction errors (loss) over multiple passes through the
    training data (epochs). Produces a trained model checkpoint that
    Milestone 10 (evaluation) and later real-time inference will load.
"""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import BASE_DIR, RANDOM_SEED
from src.dataset_torch import NetworkTrafficDataset
from src.model import BaselineMLP
from src.logger import get_logger

logger = get_logger(__name__)

CHECKPOINTS_DIR: Path = BASE_DIR / "models" / "checkpoints"

# Training hyperparameters. Defined as constants here (not buried inside
# the function) so they're easy to find and tune without digging through
# logic.
BATCH_SIZE: int = 256
LEARNING_RATE: float = 0.001
NUM_EPOCHS: int = 5


def set_seed(seed: int) -> None:
    """
    Sets random seeds for PyTorch to make training as reproducible as
    possible.

    Why this matters:
        Weight initialization and data shuffling both involve
        randomness. Without a fixed seed, re-running training produces
        slightly different results each time, making it hard to compare
        experiments or debug issues consistently.

    Args:
        seed: The seed value to use (we reuse RANDOM_SEED from config.py
            for consistency with our train/test split).
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_accuracy(
    model: nn.Module, data_loader: DataLoader, device: torch.device
) -> float:
    """
    Computes simple overall accuracy on a given dataset.

    Why only accuracy here (not precision/recall/F1 yet):
        This is a lightweight per-epoch check to monitor training
        progress and catch overfitting early. Full per-class metrics
        (critical given our class imbalance) belong in Milestone 10's
        dedicated evaluation module, not scattered inside the training
        loop.

    Args:
        model: The model to evaluate.
        data_loader: DataLoader providing evaluation batches.
        device: The device (cuda/cpu) to run evaluation on.

    Returns:
        Overall accuracy as a float between 0 and 1.
    """
    model.eval()  # Switches model to evaluation mode (disables dropout,
                  # batch norm updates - we don't have these yet, but
                  # it's correct practice to always do this before eval).

    correct_predictions = 0
    total_predictions = 0

    # torch.no_grad() disables gradient tracking, since we're not
    # training here - this saves memory and computation during eval.
    with torch.no_grad():
        for features, labels in data_loader:
            features, labels = features.to(device), labels.to(device)

            outputs = model(features)
            predicted_classes = torch.argmax(outputs, dim=1)

            correct_predictions += (predicted_classes == labels).sum().item()
            total_predictions += labels.size(0)

    model.train()  # Switch back to training mode for the next epoch.

    return correct_predictions / total_predictions


def train_model() -> None:
    """
    Runs the full training loop: loads data, builds the model, trains
    for NUM_EPOCHS epochs, evaluates after each epoch, and saves a
    checkpoint of the final trained model.
    """
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    # Load train and test datasets.
    train_dataset = NetworkTrafficDataset("train.csv")
    test_dataset = NetworkTrafficDataset("test.csv")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    # shuffle=False for test data: order doesn't matter for evaluation,
    # and keeping it fixed makes results easier to compare across runs.
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = BaselineMLP(
        input_size=train_dataset.num_features,
        num_classes=train_dataset.num_classes,
    ).to(device)

    # CrossEntropyLoss expects raw logits (which our model produces) and
    # integer class labels (which our Dataset already provides as
    # torch.long tensors) - no extra conversion needed on either side.
    criterion = nn.CrossEntropyLoss()

    # Adam: adaptive learning rate optimizer, standard reliable default.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    logger.info(
        f"Starting training: {NUM_EPOCHS} epochs, batch_size={BATCH_SIZE}, "
        f"lr={LEARNING_RATE}"
    )

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for batch_index, (features, labels) in enumerate(train_loader, start=1):
            features, labels = features.to(device), labels.to(device)

            # Standard PyTorch training step, in order:
            # 1. Clear gradients from the previous batch (otherwise they
            #    accumulate, which is wrong for standard training).
            optimizer.zero_grad()

            # 2. Forward pass: compute predictions.
            outputs = model(features)

            # 3. Compute how wrong those predictions were.
            loss = criterion(outputs, labels)

            # 4. Backward pass: compute gradients (how much each weight
            #    contributed to the error).
            loss.backward()

            # 5. Update weights using those gradients.
            optimizer.step()

            running_loss += loss.item()

            # Log progress periodically, not every single batch (with
            # ~8800 batches per epoch at batch_size=256, logging every
            # batch would flood the console/log file uselessly).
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

    # Save the trained model's weights (state_dict), not the whole
    # model object - this is the standard, recommended PyTorch practice
    # for portability and avoiding pickling issues across code versions.
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINTS_DIR / "baseline_mlp.pt"
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"Model checkpoint saved to: {checkpoint_path}")


if __name__ == "__main__":
    train_model()