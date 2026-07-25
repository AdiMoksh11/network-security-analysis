"""
model.py

Baseline deep learning model for network traffic classification.

Why we start here (not CNN/BiLSTM/Attention):
    Per our architecture discussion, we start with the simplest
    reasonable model to prove the full PyTorch pipeline works end to
    end, and to establish a real performance baseline. More complex
    blocks (Milestone 8+) are only justified if they measurably beat
    this baseline.
"""

import torch
import torch.nn as nn


class BaselineMLP(nn.Module):
    """
    A simple feedforward (fully-connected) neural network for
    multi-class traffic classification.

    Architecture:
        Input -> Linear -> ReLU -> Linear -> ReLU -> Linear -> Output

    Why two hidden layers, not one or five:
        One hidden layer is often too limited to learn non-trivial
        patterns; five is excessive for a first baseline and risks
        overfitting/slow iteration. Two hidden layers is a standard,
        reasonable starting point - we will only add complexity later
        if this proves genuinely insufficient.
    """

    def __init__(
        self, input_size: int, num_classes: int, hidden_size: int = 128
    ) -> None:
        """
        Args:
            input_size: Number of input features (e.g., 43 after our
                preprocessing pipeline).
            num_classes: Number of output classes (e.g., 15).
            hidden_size: Number of neurons in each hidden layer.
        """
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            # No activation on the final layer: CrossEntropyLoss expects
            # raw logits and applies softmax internally. Adding our own
            # softmax here would double up and break numerical stability.
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass: how input data flows through the
        network to produce output logits.

        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, num_classes) containing
            raw, unnormalized class scores (logits).
        """
        return self.network(x)


if __name__ == "__main__":
    # Quick manual test: run `python -m src.model` directly.
    # We simulate a small batch of fake data to verify the model's
    # forward pass produces correctly-shaped output, WITHOUT needing
    # the real dataset loaded.
    BATCH_SIZE = 8
    INPUT_SIZE = 43  # matches our processed feature count
    NUM_CLASSES = 15

    model = BaselineMLP(input_size=INPUT_SIZE, num_classes=NUM_CLASSES)

    fake_batch = torch.randn(BATCH_SIZE, INPUT_SIZE)
    output = model(fake_batch)

    print(f"Model architecture:\n{model}")
    print(f"\nInput shape: {fake_batch.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({BATCH_SIZE}, {NUM_CLASSES})")