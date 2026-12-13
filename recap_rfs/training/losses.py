# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Full-cohort Cox likelihood and the PAIR-TLS cosine penalty, adapted for RECAP."""

import torch
import torch.nn.functional as F


def cox_loss(log_risk, time, event):
    """Mean negative partial log likelihood, Breslow ties including same-day censoring."""
    if log_risk.ndim != 1 or not (time.shape == event.shape == log_risk.shape):
        raise ValueError("Expected three vectors of equal length")
    if not torch.isfinite(log_risk).all() or not torch.isfinite(time).all() or (time <= 0).any():
        raise ValueError("Non-finite score or invalid follow-up")
    if not ((event == 0) | (event == 1)).all() or not event.any():
        raise ValueError("Cox training needs binary status and at least one RFS event")
    order = time.argsort(descending=True)
    risk = log_risk[order]
    _, inv, counts = torch.unique_consecutive(time[order], return_inverse=True, return_counts=True)
    # All events at a given time share the risk set at the *last* index of that time.
    end = counts.cumsum(0) - 1
    denom = torch.logcumsumexp(risk, dim=0)[end[inv]]
    return (denom - risk)[event[order].bool()].mean()


def scaled_cosine_error_loss(prediction, reference, gamma=3.0):
    gap = 1 - F.cosine_similarity(prediction, reference.detach(), dim=-1)
    return gap.clamp_min(0).pow(gamma).mean()
