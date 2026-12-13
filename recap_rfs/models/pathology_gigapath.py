# Adapted from SCOPE and PAIR-TLS for RECAP (2026). See NOTICE.
from __future__ import annotations

import torch
from torch import nn

from .layers import GatedAttentionAggregator


class PathologyReferenceModel(nn.Module):
    """Patient-level H&E reference model from slide-level embeddings."""

    def __init__(
        self,
        slide_embedding_dim: int = 768,
        reference_dim: int = 768,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patient_aggregator = GatedAttentionAggregator(
            input_dim=slide_embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=reference_dim,
        )
        self.survival_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(reference_dim, 1),
        )

    def forward(
        self,
        slide_embeddings: torch.Tensor,
        slide_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if slide_mask is not None and not slide_mask.any(dim=1).all():
            raise ValueError("A pathology bag requires at least one valid H&E slide")
        reference_embedding, attention = self.patient_aggregator(slide_embeddings, slide_mask)
        log_risk = self.survival_head(reference_embedding).squeeze(-1)
        return {
            "reference_embedding": reference_embedding,
            "log_risk": log_risk,
            "slide_attention": attention,
        }
