"""CPU contracts for the analytical study. No training data or model download."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from benchmarks.text.projector_math import (
    derange,
    pick,
    policy,
    scores,
    stability_pair,
    whiten,
)
from benchmarks.text.projectors import Study, record


def test_disjoint_pairs_and_whitening():
    x = torch.randn(
        64, 2, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(32)
    )
    mu, z, _ = whiten(x)
    a, b, _ = scores((x - mu) @ z)
    torch.testing.assert_close(a, b)
    w = pick(a)
    torch.testing.assert_close(w.T @ w, torch.eye(w.shape[1], dtype=x.dtype))
    assert np.all(derange(64, 45) != np.arange(64))
    assert sorted(derange(64, 45)) == list(range(64))


def test_empty_policy_and_zero_gap():
    eye = torch.eye(4, dtype=torch.float64)
    assert pick(-eye).numel() == 0
    torch.testing.assert_close(policy(-eye), eye)
    assert stability_pair(0 * eye, eye)["proxy"] is None
    assert stability_pair(eye, -eye)["ranks"] == [4, 0]


def test_reentry_completed_pilot(tmp_path):
    study = Study.__new__(Study)
    study.out = tmp_path
    study.tag = {"smoke": True}
    path = tmp_path / "pilots/74-fixed_G/run.json"
    record(path, dict(tag=study.tag, intermediate_checkpoints=[], pilot_risk=0.7))
    assert study.train("fixed_G", 74, pilot=True) == json.loads(path.read_text())
    study.tag["smoke"] = False
    with pytest.raises(ValueError, match="Mismatched"):
        study.train("fixed_G", 74, pilot=True)
