"""CPU check for docs/losses/angular-log-mmd.md. Run python -m benchmarks.examples.angular_balance."""

import math

import torch
import torch.nn.functional as F

from losses import AngularLogMMDLoss
from losses._common import spherical_positive_coherence
from losses.spherical import _spherical_gaussian_uniform_expectation as baseline

KAPPA, P = 4 / 3, 0.5


def _sample(v: int, b: int, d: int, rho: float | None) -> torch.Tensor:
    if rho is None:
        return F.normalize(torch.randn(v, b, d, dtype=torch.float64), dim=-1)
    # Haar frame per object. Share one axis and give each view its own orthogonal residual.
    q, r = torch.linalg.qr(torch.randn(b, d, v + 1, dtype=torch.float64))
    axes = (q * r.diagonal(dim1=1, dim2=2).sign().unsqueeze(1)).movedim(-1, 0)
    return math.sqrt(rho) * axes[0] + math.sqrt(1 - rho) * axes[1:]


def _gradients(
    u: torch.Tensor, g: int, c: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-view raw R, its tangent gradient and the gradient of -log(I)."""
    v, b, _ = u.shape
    k = (KAPPA * (u @ u.mT - 1)).exp()
    raw = k.mean((1, 2)) - c
    mask = (torch.arange(v) < g).double()
    w = (mask[:, None] + mask).fill_diagonal_(0)
    neighbors = torch.einsum("ij,jbd->ibd", w, u)
    denom = 2 * b * g * (v - 1)
    coherence = 0.5 + (u * neighbors).sum() / (2 * denom)

    def tangent(y: torch.Tensor) -> torch.Tensor:
        return y - u * (u * y).sum(-1, keepdim=True)

    return (
        raw,
        2 * KAPPA / b**2 * tangent(k @ u),
        -tangent(neighbors) / (denom * coherence),
    )


def _iid(b: int, d: int, v: int, g: int) -> tuple[float, float, float, float]:
    c, tau = baseline(d, KAPPA), (d - 1) / d
    a = tau * baseline(d + 2, 2 * KAPPA)
    q = 2 * g * (v + g - 2) / v
    raw_rms = 2 * KAPPA * math.sqrt((b - 1) * a) / b**2
    inv_rms = math.sqrt(q * tau) / (b * g * (v - 1))
    candidate = max(1e-6, P * raw_rms / (v * inv_rms) - (1 - c) / b)
    return c, raw_rms, inv_rms, candidate


def _case(b: int, d: int, v: int, g: int, rho: float | None, trials: int) -> None:
    c, raw_rms, inv_rms, candidate = _iid(b, d, v, g)
    n = P * b * raw_rms / (v * inv_rms)
    eps = torch.tensor([0.01, candidate], dtype=torch.float64)
    predicted = n / (1 - c + b * eps)
    if rho is not None:
        q = 2 * g * (v + g - 2) / v
        # Sum of weights per row is V+G-2 for global rows and G for local rows.
        m2 = (g * (v + g - 2) ** 2 + (v - g) * g**2) / v
        inv_rms = math.sqrt((1 - rho) * (q + rho * m2)) / (b * g * (v - 1) * (1 + rho))
    adjusted = P * raw_rms / (v * inv_rms * ((1 - c) / b + eps))
    stats = []
    error = 0.0
    for trial in range(trials):
        u = _sample(v, b, d, rho)
        raw, dr, inv = _gradients(u, g, c)
        assert raw.min() > 0
        scale = (P / v) / (raw + eps[:, None])
        energy = dr.square().sum((1, 2)) / b
        if trial < 3:
            x = u.requires_grad_()
            alignment = torch.autograd.grad(AngularLogMMDLoss(n_global=g, p=0)(x), x)[0]
            error = max(error, ((alignment - inv).norm() / inv.norm()).item())
            for e, factor in zip(eps.tolist(), scale, strict=True):
                loss = AngularLogMMDLoss(n_global=g, log_eps=e)(x)
                actual = torch.autograd.grad(loss, x)[0]
                reg = factor[:, None, None] * dr
                error = max(
                    error, ((actual - alignment - reg).norm() / reg.norm()).item()
                )
        stats.append(
            torch.stack(
                (
                    raw.mean(),
                    energy.mean(),
                    inv.square().sum() / (v * b),
                    *(scale.square() * energy).mean(1),
                )
            )
        )
    r, raw2, inv2, *reg = torch.stack(stats).T
    reg2 = torch.stack(reg)
    # Ratio of pooled RMS norms. Paired delta-method standard error over independent batches.
    ratio = (reg2.mean(1) / inv2.mean()).sqrt()
    se = (
        ratio
        * (reg2 / reg2.mean(1, keepdim=True) - inv2 / inv2.mean()).std(1)
        / (2 * math.sqrt(trials))
    )
    print(
        f"{b=} {d=} {v=} {g=} {rho=} {trials=}  eps*={candidate:.6f} grad_err={error:.2g}"
        f"  measured/model: R={r.mean() * b / (1 - c):.4f} dR={raw2.mean().sqrt() / raw_rms:.4f}"
        f" inv={inv2.mean().sqrt() / inv_rms:.4f}"
    )
    for i in range(2):
        print(
            f"  iid={predicted[i]:.4f} adjusted={adjusted[i]:.4f} observed={ratio[i]:.4f} SE={se[i]:.4f}"
        )


def _historical_ratio(z: torch.Tensor, g: int, c: float) -> float:
    # Last-batch text diagnostic. Differentiate through normalization at the raw projector output.
    x = z.float().requires_grad_()
    u = F.normalize(x, dim=-1, eps=1e-6)
    coherence, _ = spherical_positive_coherence(u, n_global=g)
    y = F.normalize(u.double(), dim=-1, eps=1e-6)
    raw = ((KAPPA * (y @ y.mT - 1)).exp().mean((1, 2)) - c).clamp_min(0).float()

    def norm(term: torch.Tensor) -> float:
        grad = torch.autograd.grad(term, x, retain_graph=True)[0]
        return (grad - (grad * u).sum(-1, keepdim=True) * u).norm().item()

    return round(
        norm(P * (raw + 0.01).log().mean()) / max(norm(-coherence.log()), 1e-12), 6
    )


def _anchors(v: int, b: int, d: int, corr: float, g: int, trials: int = 64) -> None:
    """Pair G=2 and G=V on the same Gaussian draws. Keep actual row lengths."""
    c, _, _, candidate = _iid(b, d, v, g)
    rng = torch.Generator().manual_seed(20261222)
    stats = []
    ratios = []
    for _ in range(trials):
        shared = torch.randn(1, b, d, generator=rng, dtype=torch.float64)
        noise = torch.randn(v, b, d, generator=rng, dtype=torch.float64)
        z = math.sqrt(corr) * shared + math.sqrt(1 - corr) * noise
        length = z.norm(dim=-1, keepdim=True)
        raw, dr, inv = _gradients(z / length, g, c)
        inv2 = (inv / length).square().sum()
        energy = (P / v * dr / length).square().sum((1, 2))
        stats.append((raw, energy, inv2))
        ratios.append(_historical_ratio(z, g, c))

    raw, energy, inv2 = (torch.stack(t) for t in zip(*stats, strict=True))
    measured = torch.tensor(ratios, dtype=torch.float64)

    def reg2(eps: float) -> torch.Tensor:
        return (energy / (raw + eps).square()).sum(1)

    def pooled(eps: float) -> float:
        return (reg2(eps).mean() / inv2.mean()).sqrt().item()

    per_batch = (reg2(0.01) / inv2).sqrt()
    error = (measured - per_batch).abs().max()
    lo, hi = 0.0, 1.0
    assert pooled(lo) > 1 > pooled(hi)
    for _ in range(24):
        mid = (lo + hi) / 2
        if pooled(mid) > 1:
            lo = mid
        else:
            hi = mid
    print(
        f"{v=} {b=} {d=} {corr=} {g=} eps*={candidate:.5f} pooled={pooled(0.01):.4f}"
        f" batch={measured.mean():.4f} SD={measured.std():.4f} max_error={error:.2g}"
        f" candidate={pooled(candidate):.4f} balanced={(lo + hi) / 2:.5f}"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(20261222)
    for size in (16, 32, 64, 128, 256, 512, 1024):
        _case(size, 256, 2, 2, None, min(256, 16384 // size))
    _case(4, 3, 2, 2, None, 4096)
    _case(4, 8, 4, 1, None, 4096)
    for globals_ in (1, 2, 4):
        for cosine in (None, 0.75):
            _case(32, 64, 4, globals_, cosine, 512)
    for views, size, dim in (
        (4, 256, 256),
        (4, 32, 64),
        (8, 32, 256),
        (8, 128, 256),
        (8, 32, 64),
    ):
        for correlation in (0.0, 0.5):
            for globals_ in (2, views):
                _anchors(views, size, dim, correlation, globals_)
