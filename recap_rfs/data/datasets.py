# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Patient-level RFS records and tensor readers adapted from PAIR-TLS (2026)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SEQUENCES = ("T1WI", "T2WI", "DWI", "AP", "PVP", "DP")
ENDPOINT = "RFS:recurrence_or_all_cause_death:months"
CLINICAL = ("female", "diameter_cm", "tumour_count", "afp_ng_ml", "albi_score")
CAUSES = ("censored", "recurrence", "death")


def validate_ids(ids, repeated=False):
    if not ids.str.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*").all():
        raise ValueError("Use non-empty, path-safe pseudonyms for patient and slide IDs")
    if not repeated and ids.str.casefold().duplicated().any():
        raise ValueError("Duplicate ID, possibly across splits or centres")


def require(frame, columns):
    for col in columns:
        if (
            col not in frame
            or frame[col].isna().any()
            or frame[col].astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Missing field or value: {col}")


def read_rows(path, repeated=False):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if rows.empty:
        raise ValueError("Empty CSV")
    require(rows, ["patient_id"])
    validate_ids(rows.patient_id, repeated)
    return rows


def outcomes(rows):
    """Time from resection to first recurrence, all-cause death or right censoring."""
    require(rows, ["RFS_time", "RFS_event"])
    t, e = rows.RFS_time.to_numpy(float), rows.RFS_event.to_numpy(float)
    if not np.isfinite(t).all() or (t <= 0).any() or not np.isin(e, [0, 1]).all():
        raise ValueError("Expected RFS_time > 0 in months and RFS_event in {0, 1}")
    if "first_event_type" in rows:
        require(rows, ["first_event_type"])
        cause = rows.first_event_type
        if not cause.isin(CAUSES).all() or not np.array_equal(cause.ne("censored"), e == 1):
            raise ValueError("first_event_type is invalid or disagrees with RFS_event")
    return t, e


def clinical(rows):
    require(rows, CLINICAL)
    x = rows[list(CLINICAL)].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite clinical predictor")
    female, diameter, count, afp, albi = x.T
    if not np.isin(female, [0, 1]).all():
        raise ValueError("female must be 0 or 1")
    if (diameter <= 0).any() or (count < 1).any() or (count % 1 != 0).any() or (afp <= 0).any():
        raise ValueError("Expected positive diameter, integer lesion count and positive AFP")
    return np.column_stack([female, diameter, count >= 2, np.log(afp), albi])


def choose(rows, split):
    if split is None:
        return rows.reset_index(drop=True)
    require(rows, ["split"])
    sub = rows.loc[rows.split == split].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"Empty split: {split}")
    return sub


def load_tensor(path, patient=None):
    path = Path(path)
    if path.suffix == ".pt":
        obj = torch.load(path, weights_only=True, map_location="cpu")
        if isinstance(obj, dict):
            if patient is not None and str(obj.get("patient_id", patient)) != patient:
                raise ValueError("Mismatched patient in tensor metadata")
            for k in ("tensor", "volume", "embedding", "last_layer_embed", "array", "embeddings"):
                if k in obj:
                    obj = obj[k]
                    break
        x = torch.as_tensor(obj).float()
    elif path.suffix == ".npy":
        x = torch.from_numpy(np.load(path, allow_pickle=False)).float()
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            key = "volume" if "volume" in f else "embedding"
            x = torch.from_numpy(f[key]).float()
    else:
        raise ValueError(f"Unsupported tensor extension: {path.suffix}")
    if x.numel() == 0 or not torch.isfinite(x).all():
        raise ValueError("Empty or non-finite tensor")
    return x


class MRIData(torch.utils.data.Dataset):
    """No outcomes, H&E paths or clinical predictors reach the image model."""

    def __init__(self, rows, root):
        require(rows, SEQUENCES)
        self.paths = rows[["patient_id", *SEQUENCES]].values.tolist()
        self.root = Path(root)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        patient, *paths = self.paths[index]
        volumes = []
        for name in paths:
            x = load_tensor(self.root / name, patient)
            if x.ndim == 3:
                x = x.unsqueeze(0)
            if x.ndim != 4 or x.shape[0] != 1 or (volumes and x.shape != volumes[0].shape):
                raise ValueError("All six crops must share shape [1,D,H,W]")
            volumes.append(x)
        return torch.stack(volumes)


def slide_bags(rows, root, dim):
    require(rows, ["he_slide_embeddings"])
    bags, seen = [], set()
    for row in rows.itertuples(index=False):
        text = row.he_slide_embeddings.strip()
        paths = json.loads(text) if text.startswith("[") else text.split(";")
        if not isinstance(paths, list) or not paths:
            raise ValueError("Missing paired H&E slide")
        bag = []
        for name in paths:
            path = (Path(root) / name.strip()).resolve(strict=True)
            if path in seen:
                raise ValueError("Repeated H&E slide")
            seen.add(path)
            x = load_tensor(path, row.patient_id).squeeze()
            if x.shape != (dim,):
                raise ValueError(f"Expected one embedding of width {dim} per slide")
            bag.append(x)
        bags.append(torch.stack(bag))
    padded = torch.nn.utils.rnn.pad_sequence(bags, batch_first=True)
    mask = torch.arange(padded.size(1))[None, :] < torch.tensor(list(map(len, bags)))[:, None]
    return padded, mask
