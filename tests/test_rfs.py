"""Small hand-checkable RFS risk sets and competing event examples."""

import numpy as np
import pandas as pd
import pytest

from recap_rfs.data.datasets import outcomes
from recap_rfs.evaluation.survival import evaluate, incidence_curve, km_curve


def test_first_events_and_ties():
    t = np.array([1.0, 1.0, 1.0, 2.0, 3.0])
    causes = ["recurrence", "death", "censored", "recurrence", "death"]
    rows = pd.DataFrame({"RFS_time": t, "RFS_event": [1, 1, 0, 1, 1], "first_event_type": causes})
    time, event = outcomes(rows)
    curves = np.array(list(incidence_curve(time, causes)))
    km = np.array(list(km_curve(time, event)))
    np.testing.assert_allclose(curves[:, -1], km[:, -1])
    np.testing.assert_allclose(curves[:, -3:].sum(axis=1), 1)
    np.testing.assert_allclose(curves[1, -3:], [0.2, 0.2, 0.6])
    np.testing.assert_allclose(curves[-1, -3:], [0.5, 0.5, 0.0])


@pytest.mark.parametrize(
    "status,cause", [(0, "death"), (1, "censored"), (1, "unknown"), (0, "recurrence")]
)
def test_reject_inconsistent_endpoint(status, cause):
    rows = pd.DataFrame({"RFS_time": [3], "RFS_event": [status], "first_event_type": [cause]})
    with pytest.raises(ValueError, match="first_event_type"):
        outcomes(rows)


def test_cannot_substitute_overall_survival():
    with pytest.raises(ValueError, match="RFS_time"):
        outcomes(pd.DataFrame({"os_months": [30], "death": [1]}))


def test_windows_stratified_pairs_and_competing_events(tmp_path):
    ids = list("abcdef")
    pred = pd.DataFrame(
        {"patient_id": ids, "RECAP-MRI": [3, 2, 1, 10, 11, 12], "RECAP-MRI_group": ["low"] * 6}
    )
    labels = pd.DataFrame(
        {
            "patient_id": ids,
            "center": ["A"] * 3 + ["B"] * 3,
            "RFS_time": [12, 36, 48, 12, 36, 48],
            "RFS_event": [1, 1, 0, 1, 0, 0],
            "first_event_type": ["recurrence", "death", "censored", "death", "censored", "censored"],
        }
    )
    p, f, w = (tmp_path / x for x in ("scores.csv", "followup.csv", "windows.csv"))
    pred.to_csv(p, index=False)
    labels.iloc[::-1].to_csv(f, index=False)
    w.write_text("center,last_auc_month,last_curve_month\nB,24,36\n")
    out = tmp_path / "results"
    vals = pd.DataFrame(evaluate(p, f, out, months=(24, 36), min_controls=1, windows=w)).set_index(
        "center"
    )
    assert vals.loc["A", "auc_36m"] == 1
    assert vals.loc["B", "auc_24m"] == 0
    assert np.isnan(vals.loc["B", "auc_36m"])
    summary = pd.read_csv(out / "stratified_c_index.csv").iloc[0]
    assert summary.within_center_pairs == 5
    assert summary.stratified_c_index == pytest.approx(3 / 5)
    km = pd.read_csv(out / "km.csv")
    assert km.groupby("center").months.max().to_dict() == {"A": 48, "B": 36}
    assert km[km.center == "B"].iloc[-1].censored == 2
    cif = pd.read_csv(out / "cumulative_incidence.csv")
    assert cif[cif.center == "B"].recurrence_cif.max() == 0
    assert cif[cif.center == "B"].death_first_cif.max() == pytest.approx(1 / 3)
    labels.drop(columns="first_event_type").to_csv(f, index=False)
    evaluate(p, f, tmp_path / "composite")
    assert not (tmp_path / "composite/cumulative_incidence.csv").exists()
