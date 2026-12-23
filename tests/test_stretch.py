import pytest
import torch
from torch import nn

from benchmarks.text.gradient_gallery import gallery
from benchmarks.text.stretch_gallery import panel


def test_panels():
    old = {
        tuple(row["facts"]) for split in ("dev", "heldout") for row in gallery(split)
    }
    texts = set()
    for transfer in (False, True):
        rows = panel(transfer)
        assert len(rows) == 128
        for i, row in enumerate(rows):
            assert row["facts"] not in old
            old.add(row["facts"])
            for view in row["views"]:
                assert view not in texts
                texts.add(view)
            for j, k in enumerate(row["foils"]):
                assert rows[k]["foils"][j] == i and rows[k]["block"] == row["block"]
                assert [
                    index
                    for index, (a, b) in enumerate(
                        zip(row["facts"], rows[k]["facts"], strict=True)
                    )
                    if a != b
                ] == [[0, 1, 2, 4][j]]


@pytest.fixture
def impl():
    for name in ("transformers", "sklearn", "safetensors", "yaml"):
        pytest.importorskip(name)
    from benchmarks.text import stretch

    return stretch


def test_invariance_and_derivative(impl):
    c, v = torch.randn(
        2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(81)
    )
    f = (torch.arange(8) ^ 1)[:, None]
    with pytest.raises(ValueError):
        impl.Contrast(torch.ones_like(c), f)
    m = impl.Contrast(c, f)
    assert m.slope(3 * c + 2) == pytest.approx(3.0)
    assert m.residual(4 * v + 7) == pytest.approx(float(m.residual(v)))
    t = torch.zeros((), requires_grad=True, dtype=c.dtype)
    (dr,) = torch.autograd.grad(m.residual(c + t * v), t)
    torch.testing.assert_close(
        dr, (m.gap(v) - m.slope(v) * m.gap(c)) / c[m.keep].std(correction=0)
    )


def test_first_displacement(impl):
    model = nn.Linear(3, 2).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-7, weight_decay=0.05)
    model(torch.ones(3, dtype=torch.double)).sum().backward()
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    d = impl.displacements(model, optimizer.param_groups[0], 1.0)
    torch.testing.assert_close(
        impl.dot(d["adam"], d["adam"]),
        impl.dot(d["sgd"], d["sgd"]),
        atol=1e-25,
        rtol=1e-12,
    )
    optimizer.step()
    for k, p in model.named_parameters():
        torch.testing.assert_close(
            p - initial[k], d["adam"][k] + d["decay"][k], atol=2e-16, rtol=1e-12
        )


def test_tied_choices(impl):
    import numpy as np

    from benchmarks.text.stretch_compare import compare

    out = compare(
        np.array([1, 1, 0]),
        np.array([[1, 1], [3, 3], [0, 0]]),
        np.array([[0, 0], [0, 1], [1, 1]]),
        2,
    )
    assert out["chosen"] == [0, 1] and out["regret"] == 1
    assert out["concordance"] == pytest.approx(2.5 / 3)
    assert out["gain_ci"] == [2, 2]
