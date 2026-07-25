"""
dataset_torch.py

PyTorch Dataset wrapper for the processed CICIDS2017 train/test CSVs.

Why this file exists (separate from dataset.py):
    dataset.py handles loading and combining the RAW CSV files with
    Pandas - a completely different responsibility from wrapping
    already-processed, already-scaled data into the format PyTorch's
    DataLoader expects. Keeping these separate avoids one file trying
    to do two unrelated jobs.
"""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import PROCESSED_DATA_DIR
from src.logger import get_logger

logger = get_logger(__name__)


class NetworkTrafficDataset(Dataset):
    """
    Wraps a processed CICIDS2017 CSV (train.csv or test.csv) as a
    PyTorch Dataset.

    Why we implement __len__ and __getitem__:
        PyTorch's DataLoader requires any Dataset subclass to implement
        these two methods - __len__ so it knows how many samples exist
        (for batching/shuffling), and __getitem__ so it can fetch one
        sample at a time by index during training.
    """

    def __init__(self, csv_filename: str, label_column: str = "Label") -> None:
        """
        Args:
            csv_filename: Name of the CSV file inside data/processed/
                (e.g., "train.csv" or "test.csv").
            label_column: Name of the column containing the target class.
        """
        file_path: Path = PROCESSED_DATA_DIR / csv_filename

        if not file_path.exists():
            logger.error(f"Processed dataset not found: {file_path}")
            raise FileNotFoundError(
                f"Could not find '{csv_filename}' in {PROCESSED_DATA_DIR}. "
                f"Run 'python -m src.preprocessing' first to generate it."
            )

        logger.info(f"Loading processed dataset: {file_path}")
        df = pd.read_csv(file_path)

        # Separate features (X) from the target label (y).
        feature_columns = [col for col in df.columns if col != label_column]

        # Convert to PyTorch tensors up front (once, in __init__), rather
        # than converting row-by-row inside __getitem__. This is much
        # faster since tensor conversion has overhead we don't want to
        # repeat on every single access during training.
        self.features = torch.tensor(df[feature_columns].values, dtype=torch.float32)
        self.labels = torch.tensor(df[label_column].values, dtype=torch.long)

        self.num_features = len(feature_columns)
        self.num_classes = int(self.labels.max().item()) + 1

        logger.info(
            f"Loaded {len(self)} samples | {self.num_features} features | "
            f"{self.num_classes} classes"
        )

    def __len__(self) -> int:
        """Returns the total number of samples in the dataset."""
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns a single (features, label) pair at the given index.

        Args:
            index: The row index to fetch.

        Returns:
            A tuple of (feature_tensor, label_tensor) for that row.
        """
        return self.features[index], self.labels[index]


if __name__ == "__main__":
    # Quick manual test: run `python -m src.dataset_torch` directly.
    train_dataset = NetworkTrafficDataset("train.csv")

    # Fetch a single sample to confirm shapes look right.
    sample_features, sample_label = train_dataset[0]
    print(f"\nSample feature tensor shape: {sample_features.shape}")
    print(f"Sample feature tensor dtype: {sample_features.dtype}")
    print(f"Sample label: {sample_label.item()} (dtype: {sample_label.dtype})")
    print(f"Total samples: {len(train_dataset)}")
    print(f"Num features: {train_dataset.num_features}")
    print(f"Num classes: {train_dataset.num_classes}")