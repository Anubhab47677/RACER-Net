"""Architecture migrated from RACER_Net_Implementation_Corrected.ipynb."""

import torch
import torch.nn as nn


class AdaptiveFusionNet(nn.Module):

    def __init__(
        self,
        mode="gated",
        hidden_dim=128,
        dropout=0.4
    ):

        super().__init__()

        self.mode = mode

        if mode != "text":

            self.image_projection = nn.Sequential(
                nn.Linear(2048, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        if mode != "image":

            self.text_projection = nn.Sequential(
                nn.Linear(768, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        classifier_dim = (
            hidden_dim * 2
            if mode == "concat"
            else hidden_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

        if mode == "gated":

            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, 64),
                nn.GELU(),
                nn.Linear(64, 2)
            )

    def forward(self, image, text):

        if self.mode == "text":

            t = self.text_projection(text)

            return self.classifier(t), None

        if self.mode == "image":

            v = self.image_projection(image)

            return self.classifier(v), None

        v = self.image_projection(image)
        t = self.text_projection(text)

        combined = torch.cat([v, t], dim=1)

        if self.mode == "concat":

            return self.classifier(combined), None

        if self.mode == "equal":

            weights = torch.full(
                (v.size(0), 2),
                0.5,
                device=v.device,
                dtype=v.dtype
            )

        elif self.mode == "gated":

            weights = torch.softmax(
                self.gate(combined),
                dim=1
            )

        else:

            raise ValueError("Unknown fusion mode")

        image_weight = weights[:, 0:1]
        text_weight = weights[:, 1:2]

        fused = (
            image_weight * v
            + text_weight * t
        )

        logits = self.classifier(fused)

        return logits, weights
