# Adapted from HepatoAI-Lab/SCOPE for RECAP. See NOTICE.
"""Numerical tests independent of clinical data."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from recap_rfs.evaluation.survival import c_index, km_curve, time_auc
from recap_rfs.models.recap import RecapMRI
from recap_rfs.training.engine import risk_gradients
from recap_rfs.training.losses import cox_loss, scaled_cosine_error_loss


def test_breslow_ties_include_same_time_censors():
    t = torch.tensor([1, 1, 1, 2, 3])
    e = torch.tensor([1, 1, 0, 1, 0])
    risk = torch.arange(1.0, 6.0, dtype=torch.float64).log()
    expected = (np.log(15) + np.log(15 / 2) + np.log(9 / 4)) / 3
    for shift in [0, 1e3, -1e3]:
        assert cox_loss(risk + shift, t, e).item() == pytest.approx(expected)
    with pytest.raises(ValueError):
        cox_loss(risk, t, e * 0)


@pytest.mark.parametrize("paired", [False, True])
def test_microbatch_gradients_equal_whole_cohort(paired):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = RecapMRI({"backbone": "tiny_demo", "feature_dim": 4, "embedding_dim": 8}, alignment=paired)
    reference = torch.randn(7, 8) if paired else None
    direct = deepcopy(model).eval()
    x = torch.randn(7, 6, 1, 4, 5, 6)
    t = torch.tensor([4, 14, 20, 21, 14, 9, 6])
    e = torch.tensor([0, 1, 1, 0, 1, 1, 0])
    risk_gradients(model, list(x.split(3)), t, e, reference, weight=0.1)
    z = direct(x)
    objective = cox_loss(z["log_risk"], t, e)
    if paired:
        objective += 0.1 * scaled_cosine_error_loss(z["alignment"], reference)
    objective.backward()
    for left, right in zip(model.parameters(), direct.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=1e-5)


def test_c_index_and_auc_order_ties_support():
    t = np.arange(1.0, 6.0)
    e = np.array([1, 1, 0, 0, 0])
    for score, expected in [(-t, 1.0), (t, 0.0), (t * 0, 0.5)]:
        assert c_index(t, e, score) == expected
        assert time_auc(t, e, score, 2, min_controls=1) == expected
    assert np.isnan(time_auc(t, e, -t, 2))
    assert np.isnan(time_auc(t, e, -t, 5, min_controls=1))
    assert np.isnan(c_index(t, e * 0, -t))


def test_ipcw_and_km():
    t = np.arange(1.0, 6.0)
    e = np.array([1, 0, 1, 0, 0])
    scores = np.array([5, 2, 1, 3, 4])
    # The first event outranks both controls, the second neither.
    # G(t-) is 1 and 3/4 respectively.
    assert time_auc(t, e, scores, 3, min_controls=1) == pytest.approx(3 / 7)
    assert list(km_curve(t, e))[-1][-1] == pytest.approx(4 / 5 * 2 / 3)
    assert c_index(np.array([1, 1]), np.array([1, 0]), np.array([2.0, 1.0])) == 1.0
