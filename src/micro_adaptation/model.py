from typing import Tuple, Optional

import torch
import torch.nn as nn


class MicroAdaptationTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embedding = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.attention = nn.Linear(d_model, 1)
        self.output = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model // 2),
        )

    def forward(self, x: torch.Tensor, return_projection: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Tensor of shape (batch, seq_len, input_dim)
            return_projection: If True, return projection for contrastive loss.

        Returns:
            adaptation_prob: (batch, 1)
            attn_weights: (batch, seq_len, 1) softmax-normalised
            projection: (batch, projection_dim) if return_projection is True, else None
        """
        embedded = self.embedding(x)
        encoded = self.encoder(embedded)

        attn_logits = self.attention(encoded)
        attn_weights = torch.softmax(attn_logits, dim=1)

        context = (attn_weights * encoded).sum(dim=1)
        adaptation_prob = self.sigmoid(self.output(context))

        projection = self.projection(context) if return_projection else None

        return adaptation_prob, attn_weights, projection

