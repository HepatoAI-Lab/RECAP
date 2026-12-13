# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Fit the clinical Cox model on development records and freeze its transformation."""

import numpy as np
import torch
from scipy.optimize import minimize

from ..data.datasets import clinical, outcomes
from ..training.losses import cox_loss

CLINICAL_FEATURES = ("female", "diameter_cm", "tumour_count>=2", "ln(afp_ng_ml)", "albi_score")
FEATURES = (*CLINICAL_FEATURES, "mri_score")


def design_matrix(rows, mri=None):
    x = clinical(rows)
    if mri is None:
        return x
    x = np.column_stack([x, mri])
    if x.shape != (len(rows), len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid MRI or clinical predictors")
    return x


def fit_clinical(rows, mri=None, penalty=0.0):
    """Fit C1 without MRI or C2 with the MRI log hazard as the last covariate."""
    if set(rows.split) != {"train"}:
        raise ValueError("Cox fitting is restricted to the training split")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid penalty")
    x = design_matrix(rows, mri)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    if (scale < 1e-12).any():
        raise ValueError("At least one clinical design column is constant")
    x = torch.from_numpy((x - mean) / scale)
    time, event = map(torch.from_numpy, outcomes(rows))

    def value_grad(b):
        beta = torch.tensor(b, dtype=torch.float64, requires_grad=True)
        loss = cox_loss(x @ beta, time, event) + 0.5 * penalty * beta.square().sum()
        (grad,) = torch.autograd.grad(loss, beta)
        return loss.item(), grad.numpy()

    res = minimize(value_grad, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not res.success or not np.isfinite(res.x).all():
        raise RuntimeError(f"Clinical Cox fit failed: {res.message}")
    return {
        "features": list(CLINICAL_FEATURES if mri is None else FEATURES),
        "mean": mean.tolist(),
        "sd": scale.tolist(),
        "coefficients": res.x.tolist(),
        "penalty": penalty,
        "cutoff": float(np.median(x.numpy() @ res.x)),
    }


def clinical_score(rows, mri, fit):
    if tuple(fit["features"]) != (CLINICAL_FEATURES if mri is None else FEATURES):
        raise ValueError("Incompatible clinical feature schema")
    return ((design_matrix(rows, mri) - fit["mean"]) / fit["sd"]) @ fit["coefficients"]
