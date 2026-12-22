"""Analytic Jacobians versus public CPU kernels, with and without affine layers."""

import pytest
import torch
import torch.nn.functional as F
from torch.autograd.functional import jacobian

DT = torch.float64


@pytest.mark.parametrize(
    ("kind", "eps"),
    [("identity", 0.0), ("l2", 0.0)]
    + [(k, eps) for k in ("rms", "ln", "bn") for eps in (0.0, 0.03)],
)
def test_block_jacobian(kind: str, eps: float) -> None:
    x = torch.tensor([-1.0, -0.4, 0.2, 1.5, 3.0], dtype=DT, requires_grad=True)
    n = len(x)
    eye = torch.eye(n, dtype=DT)
    center = eye - 1 / n if kind in ("ln", "bn") else eye
    y = center @ x
    q = 1 if kind == "l2" else 1 / n

    def block(t: torch.Tensor) -> torch.Tensor:
        if kind == "ln":
            return F.layer_norm(t, (n,), eps=eps)
        if kind == "bn":
            if eps == 0:  # Ideal limit. Some torch versions require positive training eps.
                return (t - t.mean()) / t.std(correction=0)
            return F.batch_norm(t[:, None], None, None, training=True, eps=eps)[:, 0]
        if kind == "rms":
            return t * torch.rsqrt(t.square().mean() + eps)
        if kind == "l2":
            return F.normalize(t, dim=0, eps=1e-6)
        return t

    j = jacobian(block, x)
    if kind == "identity":
        torch.testing.assert_close(j, eye)
        return
    r = (q * (y @ y) + eps).sqrt()
    exact = (eye / r - q * torch.outer(y, y) / r**3) @ center
    torch.testing.assert_close(j, exact)
    torch.testing.assert_close(j @ y, eps * y / r**3)
    v = center[:, 0] - y[0] * y / (y @ y)
    torch.testing.assert_close(j @ v, v / r)
    assert torch.autograd.gradcheck(block, (x,))
    if kind in ("bn", "ln"):
        torch.testing.assert_close(j @ torch.ones_like(x), torch.zeros_like(x))
    if eps > 0 and kind in ("bn", "ln"):
        torch.testing.assert_close(jacobian(block, torch.ones_like(x)), center / eps**0.5)
    if kind == "rms" and hasattr(F, "rms_norm"):
        torch.testing.assert_close(j, jacobian(lambda u: F.rms_norm(u, (n,), eps=eps), x))


def test_affine_batch_vs_row_and_running_variance() -> None:
    x = torch.tensor([[1, 0], [1, 4], [1, 2]], dtype=DT)
    bn = torch.nn.BatchNorm1d(2, eps=0.04, momentum=1.0, dtype=DT)
    with torch.no_grad():
        bn.weight.copy_(torch.tensor([2, -1], dtype=DT))
        bn.bias.fill_(0.7)
    y = bn(x)
    torch.testing.assert_close(bn.running_var, x.var(0, correction=1))
    manual = (x - x.mean(0)) / (x.var(0, correction=0) + bn.eps).sqrt()
    torch.testing.assert_close(y, manual * bn.weight + bn.bias)
    j = jacobian(bn, x)
    torch.testing.assert_close(j[0, 0, 1, 0], -bn.weight[0] / (len(x) * bn.eps**0.5))
    bn.eval()
    frozen = jacobian(bn, 3 * x + 1)
    assert frozen[0, :, 1:].norm() == 0
    torch.testing.assert_close(frozen[0, 0, 0, 0], bn.weight[0] / (bn.running_var[0] + bn.eps).sqrt())
    torch.testing.assert_close(frozen[0, 1, 0, 1], bn.weight[1] / (bn.running_var[1] + bn.eps).sqrt())
    local = torch.nn.BatchNorm1d(2, track_running_stats=False, dtype=DT).eval()
    assert jacobian(local, x)[0, 0, 1, 0] != 0
    assert jacobian(torch.nn.LayerNorm(2, dtype=DT), x)[0, :, 1:].norm() == 0
    with pytest.raises(ValueError, match="more than 1 value"):
        bn.train()(x[:1])


def test_floor_sides_and_zero_variance() -> None:
    eps = 0.25
    x = torch.tensor([0.0, 0.1], dtype=DT)
    eye = torch.eye(2, dtype=DT)
    torch.testing.assert_close(jacobian(lambda v: F.normalize(v, dim=0, eps=eps), x), eye / eps)
    t = torch.tensor([eps], dtype=DT)
    step = 1e-6
    left, middle, right = [F.normalize(t + h, dim=0, eps=eps) for h in (-step, 0, step)]
    torch.testing.assert_close((middle - left) / step, torch.ones_like(t) / eps)
    torch.testing.assert_close(right, middle)
    assert F.layer_norm(t, (1,), 2 * t, t, eps=eps).item() == eps
    radial = torch.tensor([0.0, 1.0], dtype=DT)
    left, middle, right = [F.normalize((eps + h) * radial, dim=0, eps=eps) for h in (-step, 0, step)]
    torch.testing.assert_close((middle - left) / step, radial / eps)
    torch.testing.assert_close(right, middle)
    dup = x[:, None].repeat(1, 2)
    assert torch.linalg.matrix_rank(F.batch_norm(dup, None, None, training=True)) == 1


def test_zero_scale_can_learn() -> None:
    x = torch.tensor([[1.0, -2], [0, 3]], dtype=DT, requires_grad=True)
    ln = torch.nn.LayerNorm(2, dtype=DT)
    with torch.no_grad():
        ln.weight.zero_()
    upstream = torch.tensor([[2, 1], [1, 4]], dtype=DT)
    dx, dg, db = torch.autograd.grad(ln(x), (x, ln.weight, ln.bias), upstream)
    assert dx.norm() == 0 and dg.norm() > 0
    torch.testing.assert_close(dg, (F.layer_norm(x, (2,)) * upstream).sum(0))
    torch.testing.assert_close(db, upstream.sum(0))


def test_affine_final_ln_vs_hidden_nonlinearity() -> None:
    gen = torch.Generator().manual_seed(829)
    x = torch.randn(30, 4, generator=gen, dtype=DT)
    gamma = torch.tensor([1, -3, 1, 2], dtype=DT)
    beta = torch.tensor([1.0, 2, -0.1, -1], dtype=DT)
    z = F.layer_norm(x, (4,), gamma, beta)
    signed = torch.cat((torch.eye(4), -torch.eye(4)))
    assert torch.linalg.matrix_rank(F.normalize(signed) - signed.mean(0)) == 4
    assert torch.linalg.matrix_rank(z) == 4
    assert torch.linalg.matrix_rank(z - z.mean(0)) == 3
    activated = F.gelu(z)
    assert torch.linalg.matrix_rank(activated - activated.mean(0)) == 4
    assert not torch.allclose(activated, F.layer_norm(F.gelu(x), (4,), gamma, beta))
