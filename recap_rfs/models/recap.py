# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Six sequence-specific encoders, patient-level concatenation and RFS prediction."""

from pathlib import Path

import torch
from torch import nn

from ..data.datasets import SEQUENCES
from .mri_mars import _pool_features, load_mars_backbone


def build_encoder(cfg, initialise):
    if cfg["backbone"] == "tiny_demo":
        return nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool3d(1))
    if cfg["backbone"] != "mars":
        raise ValueError("Use mars or the explicit tiny_demo backbone")
    if initialise and not Path(cfg["mars_checkpoint"]).is_file():
        raise FileNotFoundError("A local MARS checkpoint is required")
    return load_mars_backbone(
        cfg["mars_repo"], cfg["mars_checkpoint"] if initialise else None, cfg["mars_factory"]
    )


class RecapMRI(nn.Module):
    def __init__(self, cfg, *, initialise=True, alignment=False):
        super().__init__()
        self.encoders = nn.ModuleDict({key: build_encoder(cfg, initialise) for key in SEQUENCES})
        d = cfg["embedding_dim"]
        self.fusion = nn.Sequential(
            nn.Linear(len(SEQUENCES) * cfg["feature_dim"], d), nn.GELU(), nn.LayerNorm(d)
        )
        self.survival_head = nn.Linear(d, 1, bias=False)
        self.alignment_head = nn.Linear(d, d) if alignment else None

    def forward(self, x):
        if x.ndim != 6 or tuple(x.shape[1:3]) != (6, 1):
            raise ValueError("MRI shape must be [batch,6,1,D,H,W]")
        features = [_pool_features(self.encoders[key](x[:, i])) for i, key in enumerate(SEQUENCES)]
        if any(f.shape != (len(x), self.fusion[0].in_features // 6) for f in features):
            raise ValueError("Encoder output width differs from feature_dim")
        embedding = self.fusion(torch.cat(features, dim=1))
        out = {"log_risk": self.survival_head(embedding).squeeze(1), "embedding": embedding}
        if self.alignment_head is not None:
            out["alignment"] = self.alignment_head(embedding)
        return out
