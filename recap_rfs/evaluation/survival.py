# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Held-out survival metrics. Larger scores imply greater hazard."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.datasets import CAUSES, choose, outcomes, read_rows, require


def _pairs(t, e, score):
    """Harrell's C with half credit for tied scores and events before tied censoring."""
    concordance = pairs = 0
    for i in np.flatnonzero(e):
        other = score[(t > t[i]) | ((t == t[i]) & (e == 0))]
        pairs += len(other)
        concordance += (other < score[i]).sum() + 0.5 * (other == score[i]).sum()
    return concordance, pairs


def c_index(t, e, score):
    concordance, pairs = _pairs(t, e, score)
    return float(concordance / pairs) if pairs else np.nan


def censoring_km(t, e):
    """Reverse Kaplan–Meier. Treat failures before withdrawals at each time."""
    times, idx, counts = np.unique(t, return_inverse=True, return_counts=True)
    at_risk = counts[::-1].cumsum()[::-1]
    events = np.bincount(idx, weights=e)
    remaining = at_risk - events
    frac = np.divide(counts - events, remaining, out=np.zeros_like(events), where=remaining > 0)
    g = np.r_[1.0, np.cumprod(1 - frac)]
    return times, g[idx], g


def time_auc(t, e, risk, horizon, min_controls=10, min_survival=0.05):
    """Marginal IPCW cumulative/dynamic AUC. Returns NaN when support fails."""
    cases = (t <= horizon) & (e == 1)
    controls = np.sort(risk[t > horizon])
    times, g_before, g_after = censoring_km(t, e)
    g_h = g_after[np.searchsorted(times, horizon, side="right")]
    if (
        not cases.any()
        or len(controls) < max(1, min_controls)
        or g_h < min_survival
        or g_h <= 0
        or (g_before[cases] <= 0).any()
    ):
        return np.nan
    # All controls receive the same weight and it cancels in the ratio.
    left = np.searchsorted(controls, risk[cases], side="left")
    right = np.searchsorted(controls, risk[cases], side="right")
    return float(np.average((left + right) / (2 * len(controls)), weights=1 / g_before[cases]))


def km_curve(t, e):
    if not len(t):
        return
    yield 0.0, len(t), 0, 0, 1.0
    survival = 1.0
    for u in np.unique(t):
        n = int((t >= u).sum())
        d = int(e[t == u].sum())
        c = int((t == u).sum()) - d
        survival *= 1 - d / n
        yield u, n, d, c, survival


def incidence_curve(t, first_event):
    """Aalen–Johansen recurrence and competing death, with tied events handled together."""
    t = np.asarray(t, dtype=float)
    first_event = np.asarray(first_event)
    if t.shape != first_event.shape or t.ndim != 1 or not np.isin(first_event, CAUSES).all():
        raise ValueError("Expected times and first_event_type of equal length")
    if not np.isfinite(t).all() or (t <= 0).any():
        raise ValueError("Invalid RFS_time")
    if not len(t):
        return
    rfs, recurrence, death = 1.0, 0.0, 0.0
    yield 0.0, len(t), 0, 0, 0, recurrence, death, rfs
    for u in np.unique(t):
        n = int((t >= u).sum())
        at_time = first_event[t == u]
        r = int((at_time == "recurrence").sum())
        d = int((at_time == "death").sum())
        recurrence += rfs * r / n
        death += rfs * d / n
        rfs *= 1 - (r + d) / n
        yield u, n, r, d, len(at_time) - r - d, recurrence, death, rfs


def read_windows(path):
    if path is None:
        return {}
    windows = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    require(windows, ["center", "last_auc_month", "last_curve_month"])
    if windows.center.duplicated().any():
        raise ValueError("Duplicate center in windows file")
    result = {}
    for row in windows.itertuples(index=False):
        end_auc, end_curve = int(row.last_auc_month), int(row.last_curve_month)
        if min(end_auc, end_curve) <= 0:
            raise ValueError("Follow-up windows must be positive")
        result[row.center] = (end_auc, end_curve)
    return result


def evaluate(
    predictions, followup, out, split=None, months=(12, 24, 36, 48, 60), min_controls=10, windows=None
):
    pred, labels = read_rows(predictions), choose(read_rows(followup), split)
    require(labels, ["center", "RFS_time", "RFS_event"])
    if "split" in labels and not set(labels.split) <= {"val", "test", "external"}:
        raise ValueError("Training rows or unknown splits are not held-out data")
    if set(labels.patient_id) != set(pred.patient_id):
        raise ValueError("Predictions and follow-up must match exactly by patient ID")
    if any(m <= 0 for m in months) or not months or min_controls < 1:
        raise ValueError("Expected positive months and a positive minimum control count")
    outcomes(labels)
    limits = read_windows(windows)
    if set(limits) - set(labels.center):
        raise ValueError("Unknown center in evaluation windows")
    has_cause = "first_event_type" in labels
    fields = ["patient_id", "center", "RFS_time", "RFS_event"]
    if has_cause:
        fields.append("first_event_type")
    models = ["RECAP-MRI"]
    models.extend(m for m in ("RECAP-Clinical", "Clinical-only") if m in pred)
    output_fields = [k for m in models for k in (m, m + "_group")]
    require(pred, output_fields)
    joined = labels[fields].merge(pred[["patient_id", *output_fields]], on="patient_id", validate="1:1")
    metrics, steps, incidence = [], [], []
    totals = {model: [0.0, 0] for model in models}
    for center, rows in joined.groupby("center"):
        t, e = outcomes(rows)
        last_auc, last_curve = limits.get(center, (np.inf, np.inf))
        # A window limits curve follow-up only. C-index and eligible AUCs use all available times.
        curve_t = np.minimum(t, last_curve)
        curve_e = np.where(t <= last_curve, e, 0)
        if has_cause:
            causes = np.where(t <= last_curve, rows.first_event_type, "censored")
        for model in models:
            groups = rows[model + "_group"].to_numpy()
            risk = rows[model].to_numpy(float)
            if not np.isfinite(risk).all() or not np.isin(groups, ["high", "low"]).all():
                raise ValueError("Invalid risk or group")
            concordant, pairs = _pairs(t, e, risk)
            totals[model][0] += concordant
            totals[model][1] += pairs
            vals = {
                "center": center,
                "model": model,
                "n": len(t),
                "rfs_events": int(e.sum()),
                "comparable_pairs": pairs,
                "c_index": concordant / pairs if pairs else np.nan,
            }
            if has_cause:
                vals["recurrence_first"] = int(rows.first_event_type.eq("recurrence").sum())
                vals["death_first"] = int(rows.first_event_type.eq("death").sum())
            for h in months:
                vals[f"auc_{h}m"] = time_auc(t, e, risk, h, min_controls) if h <= last_auc else np.nan
                vals[f"controls_{h}m"] = int((t > h).sum())
            for group in ("low", "high"):
                mask = groups == group
                vals[f"n_{group}"] = int(mask.sum())
                for step in km_curve(curve_t[mask], curve_e[mask]):
                    steps.append([center, model, group, *step])
                if has_cause:
                    for step in incidence_curve(curve_t[mask], causes[mask]):
                        incidence.append([center, model, group, *step])
            metrics.append(vals)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(metrics).to_csv(out / "performance.csv", index=False, na_rep="NA")
    pd.DataFrame(
        [
            [name, len(joined), pairs, hits / pairs if pairs else np.nan]
            for name, (hits, pairs) in totals.items()
        ],
        columns=["model", "n", "within_center_pairs", "stratified_c_index"],
    ).to_csv(out / "stratified_c_index.csv", index=False, na_rep="NA")
    keys = ["center", "model", "group", "months", "at_risk"]
    pd.DataFrame(steps, columns=[*keys, "rfs_events", "censored", "rfs"]).to_csv(
        out / "km.csv", index=False
    )
    if has_cause:
        pd.DataFrame(
            incidence,
            columns=[
                *keys,
                "recurrence_first",
                "death_first",
                "censored",
                "recurrence_cif",
                "death_first_cif",
                "rfs",
            ],
        ).to_csv(out / "cumulative_incidence.csv", index=False)
    return metrics
