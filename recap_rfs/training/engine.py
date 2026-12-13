# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Cox training with exact full-cohort risk sets, even for small MRI microbatches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.datasets import (
    ENDPOINT,
    SEQUENCES,
    MRIData,
    choose,
    clinical,
    outcomes,
    read_rows,
    slide_bags,
)
from ..models.clinical import fit_clinical
from ..models.pathology_gigapath import PathologyReferenceModel
from ..models.recap import RecapMRI
from ..utils.config import load_config, resolve_config_path
from .losses import cox_loss, scaled_cosine_error_loss


def fingerprint(value):
    return hashlib.sha256(value.casefold().encode("utf-8")).hexdigest()


def architecture(path):
    cfg = load_config(path)
    if tuple(cfg["sequences"]) != SEQUENCES:
        raise ValueError(f"Expected {SEQUENCES} in this order")
    model = dict(cfg["model"])
    for name in ("mars_repo", "mars_checkpoint"):
        if name in model:
            model[name] = resolve_config_path(cfg, model[name])
    return model, cfg["training"]


@torch.no_grad()
def score_all(model, batches, device):
    model.eval()
    scores = torch.cat([model(x.to(device))["log_risk"] for x in batches])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite MRI log risk")
    return scores


def train_teacher(rows, root, arch, cfg, time, event):
    device = time.device
    bags, mask = slide_bags(rows, root, arch["slide_dim"])
    bags, mask = bags.to(device), mask.to(device)
    teacher = PathologyReferenceModel(
        arch["slide_dim"], arch["embedding_dim"], arch["attention_dim"]
    ).to(device)
    optimiser = torch.optim.AdamW(teacher.parameters(), lr=cfg["pathology_lr"])
    losses = []
    for _ in range(cfg["pathology_epochs"]):
        optimiser.zero_grad(set_to_none=True)
        loss = cox_loss(teacher(bags, mask)["log_risk"], time, event)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    teacher.requires_grad_(False).eval()
    embeddings = teacher(bags, mask)["reference_embedding"].detach()
    return embeddings, teacher.state_dict(), losses


def risk_gradients(model, batches, time, event, reference=None, weight=0.0, gamma=3.0):
    """Replay deterministic MRI passes, retaining one batch graph at a time.

    eval() disables dropout and running-stat updates but preserves gradients.
    Caller must keep patient order and preprocessing identical between passes.
    """
    scores = score_all(model, batches, time.device).requires_grad_()
    loss = cox_loss(scores, time, event)
    (grad,) = torch.autograd.grad(loss, scores)
    offset, penalty = 0, 0.0
    for x in batches:
        end = offset + len(x)
        out = model(x.to(time.device))
        if not torch.allclose(out["log_risk"].detach(), scores[offset:end], atol=1e-5, rtol=1e-5):
            raise RuntimeError("Non-deterministic score replay. Check augmentation and model state.")
        objective = out["log_risk"] @ grad[offset:end]
        if reference is not None:
            align = scaled_cosine_error_loss(out["alignment"], reference[offset:end], gamma)
            align = align * (len(x) / len(scores))
            objective = objective + weight * align
            penalty += align.detach().item()
        objective.backward()
        offset = end
    if offset != len(scores):
        raise RuntimeError("Inconsistent data loader on replay")
    return {"cox": loss.item(), "alignment": penalty}


def train(manifest, config, output, device="cpu", alignment="paired", with_clinical=True):
    if Path(output).exists():
        raise FileExistsError(f"Choose a fresh training output directory: {output}")
    arch, cfg = architecture(config)
    if alignment not in {"none", "paired", "shuffled"}:
        raise ValueError("Unknown alignment mode")
    if cfg["mri_epochs"] < 1 or (alignment != "none" and cfg["pathology_epochs"] < 1):
        raise ValueError("Training requires at least one epoch")
    if alignment != "none" and (cfg["alignment_weight"] <= 0 or cfg["gamma"] < 1):
        raise ValueError("Check alignment weight and exponent")
    rows = choose(read_rows(manifest), "train")
    root = Path(manifest).resolve().parent
    if with_clinical:
        clinical(rows)
    t, e = outcomes(rows)
    if e.sum() == 0 or t[e == 1].min() >= t.max():
        raise ValueError("No informative Cox risk sets")
    time, event = [torch.as_tensor(a, device=device) for a in (t, e)]
    seed = cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    batches = DataLoader(
        MRIData(rows, root),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg.get("workers", 0),
    )
    reference, teacher, teacher_losses = None, None, []
    if alignment != "none":
        reference, teacher, teacher_losses = train_teacher(rows, root, arch, cfg, time, event)
        if alignment == "shuffled":
            # A random cycle is a derangement for a cohort of at least two.
            order = torch.randperm(len(rows), device=device)
            shuffled = torch.empty_like(reference)
            shuffled[order] = reference[order.roll(1)]
            reference = shuffled

    # All ablations must start with identical MRI weights.
    torch.manual_seed(seed)
    model = RecapMRI(arch, alignment=reference is not None).to(device)
    model.encoders.requires_grad_(cfg["fine_tune"])
    backbone = list(model.encoders.parameters())
    head = [v for k, v in model.named_parameters() if not k.startswith("encoders.")]
    optimiser = torch.optim.AdamW(
        [{"params": head, "lr": cfg["head_lr"]}, {"params": backbone, "lr": cfg["backbone_lr"]}],
        weight_decay=cfg["weight_decay"],
    )
    history = []
    for _ in range(cfg["mri_epochs"]):
        optimiser.zero_grad(set_to_none=True)
        history.append(
            risk_gradients(
                model, batches, time, event, reference, cfg["alignment_weight"], cfg["gamma"]
            )
        )
        optimiser.step()
    mri = score_all(model, batches, device).double().cpu().numpy()
    fit = fit_clinical(rows, mri, cfg["clinical_penalty"]) if with_clinical else None
    baseline = fit_clinical(rows, None, cfg["clinical_penalty"]) if with_clinical else None
    # Store only the MRI backbone, fusion and survival head for deployment.
    keep = {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("alignment_head.")}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "schema": 1,
            "endpoint": ENDPOINT,
            "arch": {k: v for k, v in arch.items() if k != "mars_checkpoint"},
            "sequences": list(SEQUENCES),
            "mri": keep,
            "mri_cutoff": float(np.median(mri)),
            "clinical": fit,
            "clinical_only": baseline,
        },
        out / "recap.pt",
    )
    if teacher is not None:
        torch.save(teacher, out / "teacher.training-only.pt")
    audit = {
        "endpoint": ENDPOINT,
        "cutoff_method": "median of training scores, high if strictly greater",
        "clinical_only": baseline,
        "seed": seed,
        "n_train": len(rows),
        "rfs_events_train": int(e.sum()),
        "config": cfg,
        "alignment": alignment,
        "backbone": arch["backbone"],
        "teacher_loss": teacher_losses,
        "mri_loss": history,
        "mri_cutoff": float(np.median(mri)),
        "clinical": fit,
        "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(Path(config).read_bytes()).hexdigest(),
        "torch_version": str(torch.__version__),
        "device": str(device),
        "train_ids_sha256": [fingerprint(x) for x in rows.patient_id],
    }
    (out / "training.local.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8"
    )
    return out / "recap.pt"
