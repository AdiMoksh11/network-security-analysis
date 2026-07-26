"""
evaluate.py

Loads the trained baseline MLP checkpoint and computes detailed,
per-class evaluation metrics on the test set.

Why this file exists:
    Overall accuracy hides how well the model handles rare classes.
    This module answers the real question: for EACH of our 15 attack
    types, how well does the model actually detect it?
"""

import joblib
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.dataset_torch import NetworkTrafficDataset
from src.model import BaselineMLP
from src.preprocessing import ENCODERS_DIR
from src.train import CHECKPOINTS_DIR, BATCH_SIZE
from src.logger import get_logger

logger = get_logger(__name__)


def load_trained_model(input_size: int, num_classes: int, device: torch.device, checkpoint_filename: str = "baseline_mlp.pt") -> BaselineMLP:
    """
    Recreates the BaselineMLP architecture and loads saved weights into it.

    Why we must recreate the architecture first:
        We saved only state_dict() (the weights) during training, not
        the full model object - this is the standard PyTorch practice
        for portability. Loading requires an architecturally-identical
        model instance to load those weights into.

    Args:
        input_size: Number of input features (must match training).
        num_classes: Number of output classes (must match training).
        device: Device to load the model onto.

    Returns:
        The model with trained weights loaded, in evaluation mode.
    """
    checkpoint_path = CHECKPOINTS_DIR / checkpoint_filename
    # checkpoint_path = CHECKPOINTS_DIR / "baseline_mlp.pt"

    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}. Run 'python -m src.train' first."
        )

    model = BaselineMLP(input_size=input_size, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    logger.info(f"Loaded trained model from: {checkpoint_path}")
    return model


def run_evaluation(checkpoint_filename: str = "baseline_mlp.pt") -> None:
    """
    Runs the full evaluation: loads the model and test set, generates
    predictions for all test samples, and prints a per-class
    classification report and confusion matrix.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating on device: {device}")

    test_dataset = NetworkTrafficDataset("test.csv")
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = load_trained_model(
        input_size=test_dataset.num_features,
        num_classes=test_dataset.num_classes,
        device=device,
        checkpoint_filename=checkpoint_filename,
    )

    # Load the label encoder to get human-readable class names for the
    # report, instead of just seeing raw integers 0-14.
    label_encoder = joblib.load(ENCODERS_DIR / "label_encoder.joblib")
    class_names = list(label_encoder.classes_)

    all_predictions: list[int] = []
    all_true_labels: list[int] = []

    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            predicted_classes = torch.argmax(outputs, dim=1)

            all_predictions.extend(predicted_classes.cpu().tolist())
            all_true_labels.extend(labels.tolist())

    logger.info("=== Per-class classification report ===")
    report = classification_report(
        all_true_labels,
        all_predictions,
        target_names=class_names,
        digits=4,
        zero_division=0,  # Avoids crashing/warning-spam if a class has
                            # zero predicted samples (likely for Heartbleed).
    )
    print(report)

    logger.info("=== Confusion matrix ===")
    conf_matrix = confusion_matrix(all_true_labels, all_predictions)
    print("\nConfusion Matrix (rows=true, columns=predicted):")
    print("Classes:", class_names)
    print(conf_matrix)


if __name__ == "__main__":
    import sys
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else "baseline_mlp.pt"
    run_evaluation(checkpoint_filename=checkpoint)