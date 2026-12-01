"""1D CNN that reads a KOI's three folded views and scores it as planet or not.

Input per KOI:

- ``x_seq``: (3, 100) scaled channels (odd, even, secondary), from
  ``scale_by_std()``
- ``x_extra``: 4 numbers in this order: ``flag_odd``, ``flag_even``,
  ``flag_secondary``, ``log_std``

Architecture (``B`` = batch size):

1. Four convolution blocks, each ``Conv1d(kernel_size=3, no padding)`` ->
   ``BatchNorm1d`` -> ``Dropout1d(conv_dropout)`` -> ``ReLU``, with 16, 32,
   64 and 128 filters; the first three are followed by ``MaxPool1d(2)``.
   ``Dropout1d`` zeroes whole channels (all positions of a filter) and
   multiplies the others by ``1 / (1 - conv_dropout)``. Length: 100 -> 98 ->
   49 -> 47 -> 23 -> 21 -> 10 -> 8, so the result is (B, 128, 8).
2. Global average pooling and global max pooling over the 8 positions, each
   (B, 128), concatenated with ``x_extra`` -> (B, 260).
3. Classifier: ``Linear(260, 64)`` -> ``ReLU`` -> ``Dropout(dense_dropout)``
   -> ``Linear(64, 16)`` -> ``ReLU`` -> ``Dropout(dense_dropout)`` ->
   ``Linear(16, 1)``.

Dropout acts only in training mode (``model.train()``); ``model.eval()``
turns it off. A rate of 0 turns that dropout off. The dropout layers have no
weights, so the rates don't change the number of weights.

The model returns **logits** (no sigmoid): train it with
``nn.BCEWithLogitsLoss`` and call ``torch.sigmoid`` on the output to get the
probability of "planet". About 50,000 weights.
"""

import torch
from torch import nn

N_CHANNELS = 3
N_EXTRA = 4
CONV_DROPOUT = 0.2
DENSE_DROPOUT = 0.3


class ExoplanetCNN(nn.Module):
    """The planet / not-planet classifier described in the module docstring."""

    def __init__(
        self, conv_dropout: float = CONV_DROPOUT, dense_dropout: float = DENSE_DROPOUT
    ) -> None:
        """Create the convolution blocks and the classifier layers.

        Args:
            conv_dropout: Share of channels that ``Dropout1d`` zeroes after
                each ``BatchNorm1d`` of the convolution blocks (0 = off).
            dense_dropout: Share of values that ``Dropout`` zeroes after the
                two hidden dense layers (0 = off).
        """
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 16, 3, 1, 0),
            nn.BatchNorm1d(16),
            nn.Dropout1d(conv_dropout),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, 1, 0),
            nn.BatchNorm1d(32),
            nn.Dropout1d(conv_dropout),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, 1, 0),
            nn.BatchNorm1d(64),
            nn.Dropout1d(conv_dropout),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, 1, 0),
            nn.BatchNorm1d(128),
            nn.Dropout1d(conv_dropout),
            nn.ReLU(),
        )

        self.global_avg = nn.AdaptiveAvgPool1d(1)
        self.global_max = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(128 * 2 + N_EXTRA, 64),
            nn.ReLU(),
            nn.Dropout(dense_dropout),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Dropout(dense_dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_extra: torch.Tensor) -> torch.Tensor:
        """Score a batch of KOIs.

        Args:
            x_seq: (B, 3, 100) scaled channels.
            x_extra: (B, 4) ``[flag_odd, flag_even, flag_secondary, log_std]``.

        Returns:
            (B,) logits: positive means "planet" is more likely; apply
            ``torch.sigmoid`` for a probability between 0 and 1.
        """
        cnn_output = self.conv(x_seq)

        avg_feat = self.global_avg(cnn_output).squeeze(-1)
        max_feat = self.global_max(cnn_output).squeeze(-1)

        combined = torch.cat([avg_feat, max_feat, x_extra], dim=1)

        return self.fc(combined).squeeze(-1)
