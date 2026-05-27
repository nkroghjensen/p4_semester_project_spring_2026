"""
Dense undercomplete autoencoder for IMS Test 2 normalised FFT magnitude
tensors (154 bins per window).

Architecture 154→64→32→16→32→64→154: three encoder linears with leaky ReLU
(slope 0.01) after each except the bottleneck; the decoder mirrors this with
a linear output and no final activation.

Dropout: one layer after encoder L1's leaky ReLU and one after decoder L1's
leaky ReLU — not before the bottleneck and not after the output linear.

Weights use PyTorch defaults; call ``torch.manual_seed`` before construction
for reproducible initialisation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

# Fixed architecture numbers from Ch. 4 §4.6
INPUT_DIM: int = 154
ENCODER_WIDTHS: tuple[int, int, int] = (64, 32, 16)
DECODER_WIDTHS: tuple[int, int, int] = (32, 64, 154)
DEFAULT_LEAKY_SLOPE: float = 0.01
DEFAULT_DROPOUT: float = 0.1


class AutoEncoder(nn.Module):
    """154-dim dense undercomplete autoencoder.

    ``input_dim`` defaults to 154 (tests may override). ``encoder_widths`` and
    ``decoder_widths`` are three layer widths each; the last decoder width
    must match ``input_dim``. ``leaky_slope`` sets every LeakyReLU; ``dropout``
    applies after encoder L1 and decoder L1 only.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        encoder_widths: Sequence[int] = ENCODER_WIDTHS,
        decoder_widths: Sequence[int] = DECODER_WIDTHS,
        leaky_slope: float = DEFAULT_LEAKY_SLOPE,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()

        if len(encoder_widths) != 3:
            raise ValueError(
                f"encoder_widths must have length 3; got {len(encoder_widths)}"
            )
        if len(decoder_widths) != 3:
            raise ValueError(
                f"decoder_widths must have length 3; got {len(decoder_widths)}"
            )
        if decoder_widths[-1] != input_dim:
            raise ValueError(
                f"decoder_widths[-1] ({decoder_widths[-1]}) must equal "
                f"input_dim ({input_dim}); the autoencoder reconstructs to "
                f"the input shape."
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must lie in [0, 1); got {dropout}")
        if leaky_slope < 0.0:
            raise ValueError(
                f"leaky_slope must be non-negative; got {leaky_slope}"
            )

        e1, e2, bottleneck = encoder_widths
        d1, d2, out = decoder_widths

        # Encoder: dropout after L1 only; bottleneck has no activation
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, e1),
            nn.LeakyReLU(negative_slope=leaky_slope),
            nn.Dropout(p=dropout),
            nn.Linear(e1, e2),
            nn.LeakyReLU(negative_slope=leaky_slope),
            nn.Linear(e2, bottleneck),
        )

        # Decoder: same dropout pattern as encoder
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, d1),
            nn.LeakyReLU(negative_slope=leaky_slope),
            nn.Dropout(p=dropout),
            nn.Linear(d1, d2),
            nn.LeakyReLU(negative_slope=leaky_slope),
            nn.Linear(d2, out),
        )

        self.input_dim = input_dim
        self.bottleneck_dim = bottleneck
        self.leaky_slope = leaky_slope
        self.dropout_p = dropout

    # Convenience accessors
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Bottleneck representation of ``x``."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruction from bottleneck ``z``."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full forward pass; accepts ``(input_dim,)``, ``(N, input_dim)``, or
        higher-rank batches."""
        return self.decoder(self.encoder(x))
