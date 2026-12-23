import pytest
import torch
from torch import nn

for package in ("transformers", "sklearn", "safetensors", "yaml"):
    pytest.importorskip(package)

from benchmarks.text.gradient_audit import drift, effective_rank, probe_head, scores  # noqa: E402


def test_tie_and_factors():
    foils = torch.tensor([[1], [0]])
    blocks = torch.arange(2)
    tie, _ = scores(torch.ones(2, 2), foils, blocks)
    assert (tie["r1"], tie["mrr"], tie["margin"]) == (0, 0.5, 0)
    good, parts = scores(torch.eye(2), foils, blocks)
    assert good["factors"] == [1.0] and parts == [good, good]


def test_batch_dependence_and_geometry():
    x = torch.randn(12, 4, generator=torch.Generator().manual_seed(71))
    assert probe_head(nn.Linear(4, 3), x)["vjp_dispersion"] < 1e-12
    layer = nn.BatchNorm1d(4)
    layer.running_var.fill_(4)
    bn = probe_head(layer, x)
    assert bn["fixed_own_norm"] == pytest.approx((4 + layer.eps) ** -0.5)
    assert bn["fixed_cross_norm"] == 0 < bn["batch_cross_norm"]
    y = x.reshape(6, 2, 4)
    _, last = drift(y, None)
    assert drift(-y, last)[0]["gram_rms"] == 0
    assert effective_rank(torch.ones_like(y)) == 0
