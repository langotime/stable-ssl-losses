"""Spectral rules and diagnostics for the text projector study. All inputs are rows."""

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor


def whiten(x: Tensor, *, shrink: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Rows are [object, view, feature]. Return the supported PCA coordinates."""
    x = x.flatten(0, 1).double()
    mu = x.mean(0)
    z = x - mu
    cov = z.T @ z / len(z)
    if shrink:
        from sklearn.covariance import ledoit_wolf

        cov = torch.as_tensor(
            ledoit_wolf(z.cpu().numpy(), assume_centered=True)[0], device=x.device
        )
    a, u = torch.linalg.eigh(cov)
    valid = a > torch.finfo(a.dtype).eps * len(a) * a[-1]
    if not valid.any():
        raise ValueError("No whitening support")
    return mu, (u[:, valid] * a[valid].rsqrt()).flip(1), a


def scores(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    a, b = x.unbind(1)
    c = (a.T @ b + b.T @ a) / (2 * len(x))
    cov = (a.T @ a + b.T @ b) / (2 * len(x))
    return 2 * c - torch.eye(len(c), device=c.device, dtype=c.dtype), 2 * c - cov, c


def pick(score: Tensor, k: int | None = None) -> Tensor:
    """Orthonormal columns, including a possible empty solution."""
    a, u = torch.linalg.eigh((score + score.T) / 2)
    return u[:, a > 0] if k is None else u.flip(1)[:, :k]


def haar(d: int, k: int, seed: int, like: Tensor) -> Tensor:
    q, _ = torch.linalg.qr(
        torch.randn(
            d, k, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        )
    )
    return q.to(like)


def policy(matrix: Tensor) -> Tensor:
    w = pick(matrix)
    return (
        w
        if w.size(1)
        else torch.eye(len(matrix), device=matrix.device, dtype=matrix.dtype)
    )


def derange(n: int, seed: int) -> np.ndarray:
    if n < 2:
        raise ValueError("Need distinct objects")
    order = np.random.default_rng(seed).permutation(n)
    return np.roll(order, 1)[np.argsort(order)]


def stability_pair(a: Tensor, b: Tensor) -> dict:
    values = torch.linalg.eigvalsh(a).abs()
    gap = values.min().item()
    nullity = int((values <= torch.finfo(a.dtype).eps * len(a) * values.max()).sum())
    p, q = pick(a), pick(b)
    dist = (p @ p.T - q @ q.T).norm().item()
    error = (a - b).norm().item()
    return dict(
        error=error,
        distance=dist,
        gap=gap,
        nullity=nullity,
        proxy=None if nullity else error / gap,
        ranks=[p.size(1), q.size(1)],
        gap_slack=error - gap * dist,
        rank_slack=dist**2 - abs(p.size(1) - q.size(1)),
    )


def reconstruction(x: Tensor, train: Tensor, draws: int = 16) -> dict:
    """Full-coordinate error per feature and object, both row orders."""
    s, emp, c = scores(train)
    w = policy(s)
    d, k = w.shape
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    shuffled = scores(
        torch.stack((train[:, 0], train[derange(len(train), 741), 1]), dim=1)
    )[0]
    heads = dict(
        selected=w,
        pca=eye[:, :k],
        empirical=pick(emp),
        shuffled=pick(shuffled),
        identity=eye,
        zero=eye[:, :0],
        half=pick(s, k // 2),
        twice=pick(s, 2 * k),
    )
    heads.update({f"haar_{i}": haar(d, k, 9700 + i, x) for i in range(draws)})
    maps = {name: u @ u.T for name, u in heads.items()}
    maps["soft"] = c
    return {
        name: (x @ m - x.flip(1)).square().mean((1, 2)).tolist()
        for name, m in maps.items()
    }


def synthetic(smoke: bool) -> dict:
    """Independent synthetic blocks. Never pool different sizes or score types."""
    gen = torch.Generator().manual_seed(74)
    d = 32

    def normal(n: int) -> Tensor:
        return torch.randn(n, d, dtype=torch.float64, generator=gen)

    result = {}
    for m in [128] if smoke else [128, 256, 512]:
        for kind in ["cross", "gradient"]:
            rows = []
            for floor in [0.01, 0.05, 0.2, "tie", "all", "none", "nuisance"]:
                for _ in range(2 if smoke else 100):
                    v = torch.linspace(-0.4, 0.4, d, dtype=torch.float64)
                    rho = 0.5 + v.sign() * v.abs().clamp_min(
                        floor if isinstance(floor, float) else 0
                    )
                    if floor == "tie":
                        rho[0] = 0.5
                    if floor in ("all", "none"):
                        rho.fill_(0.8 if floor == "all" else 0.2)
                    if floor == "nuisance":
                        rho[0] = 0.99
                    u = torch.linalg.qr(normal(d))[0]
                    truth = (u * (2 * rho - 1)) @ u.T
                    estimates = []
                    for _ in range(4):
                        if kind == "cross":
                            common = normal(m) * rho.sqrt()
                            views = [
                                (common + normal(m) * (1 - rho).sqrt()) @ u.T
                                for _ in range(2)
                            ]
                            estimates.append(scores(torch.stack(views, dim=1))[0])
                        else:
                            noise = normal(d)
                            estimates.append(truth + (noise + noise.T) / (2 * m) ** 0.5)
                    rows.append(
                        dict(
                            floor=floor,
                            first=stability_pair(*estimates[:2]),
                            second=stability_pair(*estimates[2:]),
                            truth=stability_pair(truth, estimates[0]),
                        )
                    )
            main = [
                r
                for r in rows
                if isinstance(r["floor"], float) and r["first"]["proxy"] is not None
            ]
            y = [r["second"]["distance"] for r in main]
            x = np.asarray([r["first"]["proxy"] for r in main])
            stats = {}
            for name, vals in dict(
                proxy=x,
                error=[r["first"]["error"] for r in main],
                inverse_gap=[1 / r["first"]["gap"] for r in main],
                permuted=np.random.default_rng(74).permutation(x),
            ).items():
                stats[name] = (
                    float(spearmanr(vals, y).statistic)
                    if np.ptp(vals) and np.ptp(y)
                    else None
                )
            result[f"{kind}_{m}"] = dict(rows=rows, correlations=stats)
    return result
