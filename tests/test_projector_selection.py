"""Finite-dimensional checks for the three analytical head results."""

from itertools import product

import torch

DT = torch.float64


def _head(score: torch.Tensor) -> torch.Tensor:
    a, u = torch.linalg.eigh(score)
    return u[:, a > 0].T


def test_whitened_reconstruction_tie_and_soft_excess() -> None:
    rho = torch.tensor([0.25, 0.5, 0.75], dtype=DT)
    eye = torch.eye(3, dtype=DT)
    x = torch.cat([eye, 0 * eye], dim=1)
    y = torch.cat([rho.diag(), (1 - rho.square()).sqrt().diag()], dim=1)
    c = y @ x.T
    w = _head(2 * c - eye)
    p = w.T @ w
    assert len(w) == 1

    def risk(m: torch.Tensor) -> torch.Tensor:
        return (m @ x - y).square().sum()

    for mask in product([0.0, 1.0], repeat=3):
        q = torch.tensor(mask, dtype=DT).diag()
        torch.testing.assert_close(risk(q), risk(c) + (q - c).square().sum())
        assert risk(q) >= risk(p) - 1e-12
        if torch.isclose(risk(q), risk(p)):
            assert sum(mask) >= len(w)
    torch.testing.assert_close(risk(p), risk(torch.tensor([0, 1, 1], dtype=DT).diag()))
    assert risk(c) < risk(p)
    assert len(_head(-eye)) == 0 and len(_head(eye)) == 3


def test_gain_slope_from_directional_derivative() -> None:
    theta = torch.tensor([0.3, -0.7], dtype=DT, requires_grad=True)

    def delta(t: torch.Tensor) -> torch.Tensor:
        return t.sin().diag()

    def moment(t: torch.Tensor) -> torch.Tensor:
        d = delta(t)
        return d.T @ d / len(d)

    def risk(t: torch.Tensor) -> torch.Tensor:
        return (t - 1).square().sum() / 2

    (r,) = torch.autograd.grad(risk(theta), theta)
    _, score = torch.autograd.functional.jvp(moment, theta, r)
    w = _head(score)
    assert len(w) == 1
    best = torch.linalg.eigvalsh(score).clamp_min(0).sum() / 2
    for head in [w, torch.eye(2, dtype=DT), torch.tensor([[0.6, 0.3]], dtype=DT)]:
        loss = (delta(theta) @ head.T).square().sum(1).mean() / 2
        (g,) = torch.autograd.grad(loss, theta)
        eta = torch.zeros((), dtype=DT, requires_grad=True)
        (slope,) = torch.autograd.grad(risk(theta) - risk(theta - eta * g), eta)
        torch.testing.assert_close(slope, (head @ score @ head.T).trace() / 2)
        if head is w:
            torch.testing.assert_close(slope, best)
        else:
            assert slope < best


def test_rotated_subspace_and_rank_flip_at_gap() -> None:
    score = torch.tensor([1.0, -0.5, 1.0], dtype=DT).diag()
    gap = torch.linalg.eigvalsh(score).abs().min()
    w = _head(score)
    p = w.T @ w
    for error in [torch.tensor([[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0]], dtype=DT),
                  torch.tensor([-1.0, 0, 0], dtype=DT).diag()]:
        v = _head(score + error)
        dist = (p - v.T @ v).norm()
        assert 0 < gap * dist <= error.norm()
        assert abs(len(w) - len(v)) <= dist.square()
        if error.norm() < gap:
            assert len(w) == len(v)
    # At equality the strict selector discards a positive mode that reaches zero.
    tied = torch.tensor([0.5, -0.5], dtype=DT).diag()
    assert len(_head(tied)) == 1
    assert len(_head(tied - torch.tensor([0.5, 0], dtype=DT).diag())) == 0


def test_out_of_fold_whitening_score() -> None:
    x = torch.tensor([[1.0, 2.0, 0.0], [1.0, 0.0, 0.0]], dtype=DT)
    y = torch.tensor([[0.4, 0.0, 1.0], [0.3, 0.6, 0.0]], dtype=DT)
    score = y @ x.T + x @ y.T - x @ x.T
    w = _head(score)
    p = w.T @ w
    torch.testing.assert_close((p @ x - y).square().sum(), y.square().sum() - (score @ p).trace())
    wrong = _head(y @ x.T + x @ y.T - torch.eye(2, dtype=DT))
    assert (p @ x - y).norm() < (wrong.T @ wrong @ x - y).norm()
