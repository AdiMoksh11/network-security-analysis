"""
pipeline_check.py

End-to-end integration check: DataLoader -> real batch -> model -> output.

Why this file exists:
    Milestone 7 tested the Dataset and Model independently. This script
    proves they work correctly TOGETHER with real data on the actual
    GPU, catching integration issues (shape mismatches, device
    placement errors) before we write the full training loop.
"""

import torch
from torch.utils.data import DataLoader

from src.dataset_torch import NetworkTrafficDataset
from src.model import BaselineMLP
from src.logger import get_logger

logger = get_logger(__name__)


def run_pipeline_check() -> None:
    """
    Loads real training data, wraps it in a DataLoader, runs one batch
    through the model, and reports shapes + device placement.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_dataset = NetworkTrafficDataset("train.csv")

    # batch_size=64: a small, standard starting point. shuffle=True is
    # essential for training (Milestone 9) so the model sees a random
    # mix of classes each epoch, not e.g. all BENIGN rows first.
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    model = BaselineMLP(
        input_size=train_dataset.num_features,
        num_classes=train_dataset.num_classes,
    ).to(device)

    # Pull exactly ONE batch to verify the pipeline, using next(iter(...))
    # rather than a full loop - we don't need to process all ~35,000
    # batches just to confirm shapes are correct.
    features, labels = next(iter(train_loader))
    features, labels = features.to(device), labels.to(device)

    logger.info(f"Batch features shape: {features.shape} on {features.device}")
    logger.info(f"Batch labels shape: {labels.shape} on {labels.device}")

    outputs = model(features)
    logger.info(f"Model output shape: {outputs.shape} on {outputs.device}")

    predicted_classes = torch.argmax(outputs, dim=1)
    logger.info(f"Sample predicted classes (untrained, random): {predicted_classes[:10].tolist()}")
    logger.info(f"Sample true labels: {labels[:10].tolist()}")

    logger.info("Pipeline check PASSED: data -> model -> output works end-to-end.")


if __name__ == "__main__":
    run_pipeline_check()