# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Preoperative inference from registered MRI with optional clinical predictors."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data.datasets import ENDPOINT, SEQUENCES, MRIData, choose, read_rows
from .models.clinical import clinical_score
from .models.recap import RecapMRI
from .training.engine import fingerprint, score_all


def predict(
    manifest, checkpoint, output, split=None, device="cpu", mri_only=False, mars_repo=None, batch_size=1
):
    rows = choose(read_rows(manifest), split)
    if "split" in rows and rows.split.eq("train").any():
        raise ValueError("Prediction set contains training rows")
    audit = Path(checkpoint).parent / "training.local.json"
    if audit.is_file():
        used = set(json.loads(audit.read_text(encoding="utf-8"))["train_ids_sha256"])
        if any(fingerprint(value) in used for value in rows.patient_id):
            raise ValueError("Prediction set contains training IDs")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        state.get("endpoint") != ENDPOINT
        or state.get("schema") != 1
        or tuple(state["sequences"]) != SEQUENCES
    ):
        raise ValueError("Incompatible RECAP checkpoint or endpoint")
    if mars_repo is not None:
        state["arch"]["mars_repo"] = str(Path(mars_repo).resolve())
    net = RecapMRI(state["arch"], initialise=False)
    net.load_state_dict(state["mri"], strict=True)
    batches = DataLoader(MRIData(rows, Path(manifest).resolve().parent), batch_size=batch_size)
    mri = score_all(net.to(device), batches, device).double().cpu().numpy()
    table = pd.DataFrame({"patient_id": rows.patient_id, "RECAP-MRI": mri})
    table["RECAP-MRI_group"] = np.where(mri > state["mri_cutoff"], "high", "low")
    if not mri_only:
        if state["clinical"] is None:
            raise ValueError("This checkpoint is MRI only. Use --mri-only.")
        c = clinical_score(rows, mri, state["clinical"])
        table["RECAP-Clinical"] = c
        table["RECAP-Clinical_group"] = np.where(c > state["clinical"]["cutoff"], "high", "low")
        b = clinical_score(rows, None, state["clinical_only"])
        table["Clinical-only"] = b
        table["Clinical-only_group"] = np.where(b > state["clinical_only"]["cutoff"], "high", "low")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    return table
