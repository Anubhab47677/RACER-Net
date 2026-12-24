"""Architecture migrated from RACER_Net_Implementation_Corrected.ipynb."""

import torch
import torch.nn as nn


class RACERNet(nn.Module):

    def __init__(
        self,
        hidden_dim=128,
        dropout=0.4,
        adaptive=True,
        interaction=True
    ):

        super().__init__()

        self.adaptive = adaptive
        self.interaction_enabled = interaction

        # M1: Modality projections

        self.image_projection = nn.Sequential(
            nn.Linear(2048, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.text_projection = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Cross-modal interaction

        if interaction:

            self.interaction = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        # M2: Modality reliability estimation

        if adaptive:

            self.image_reliability = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )

            self.text_reliability = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.GELU(),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )

        # Classification head

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, image, text):

        v = self.image_projection(image)
        t = self.text_projection(text)

        # M2: Estimate feature reliability

        if self.adaptive:

            rv = self.image_reliability(v)
            rt = self.text_reliability(t)

            reliability = torch.cat(
                [rv, rt], dim=1
            )

            # M3: Residual adaptive fusion

            alpha = 0.5 + 0.5 * (rv - rt)
            beta = 1 - alpha

            weights = torch.cat(
                [alpha, beta], dim=1
            )

        else:

            alpha = torch.full(
                (v.size(0), 1),
                0.5,
                device=v.device,
                dtype=v.dtype
            )

            beta = 1 - alpha

            weights = torch.cat(
                [alpha, beta], dim=1
            )

            reliability = None

        fused = alpha * v + beta * t

        # Learn cross-modal feature interactions

        if self.interaction_enabled:

            cross_features = torch.cat([
                torch.abs(v - t),
                v * t
            ], dim=1)

            cross_embedding = self.interaction(
                cross_features
            )

            fused = fused + 0.25 * cross_embedding

        logits = self.classifier(fused)

        return logits, weights, reliability
