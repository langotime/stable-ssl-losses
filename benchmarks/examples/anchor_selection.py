"""Exact anchor-subset checks. Run python -m benchmarks.examples.anchor_selection."""

from functools import partial
from itertools import combinations

import torch
import torch.nn.functional as F

from losses._common import mse_view_invariance, spherical_positive_coherence


def _check(z: torch.Tensor, corr: float) -> None:
    v, b, d = z.shape
    check = partial(torch.testing.assert_close, rtol=1e-9, atol=1e-14)
    z.requires_grad_()
    u = F.normalize(z, dim=-1)

    def measure(group: tuple[int, ...]):
        # Move selected anchors to the front, differentiate in the original row order.
        order = list(group) + [i for i in range(v) if i not in group]
        mse = mse_view_invariance(z[order], len(group))
        _, score = spherical_positive_coherence(u[order], n_global=len(group))
        dm = torch.autograd.grad(mse, z)[0]
        ds = torch.autograd.grad(score, z, retain_graph=True)[0]
        return score.detach(), ds, mse.detach(), dm.square().sum()

    full, grad, loss, energy = measure(tuple(range(v)))
    singles = [measure((i,)) for i in range(v)]
    for g in (2, v // 2) if v > 4 else (2,):
        results = [measure(group) for group in combinations(range(v), g)]
        scores, grads, losses, energies = (
            torch.stack(t) for t in zip(*results, strict=True)
        )
        factor = (v - g) / (g * (v - 1))
        for samples, center, index in ((scores, full, 0), (grads, grad, 1)):
            rows = torch.stack([s[index] for s in singles])
            check(samples.mean(0), center)
            check(
                (samples - center).square().sum() / len(samples),
                factor * (rows - center).square().sum() / v,
            )
        check(losses.mean(), (1 + factor) * loss)
        check(energies - energy, 4 * (1 / g + 1 / v) * (losses - loss) / (b * d))
        print(
            f"corr={corr} V={v} G={g} B={b} D={d}  I={full:.6f} subset_SD={scores.std(correction=0):.6f}"
            f"  MSE_ratio={losses.mean() / loss:.4f}  grad_RMS_ratios:"
            f" I={(grads.square().sum() / len(grads)).sqrt() / grad.norm():.4f}"
            f" MSE={(energies.mean() / energy).sqrt():.4f}"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for views, batch, dim in ((4, 256, 256), (8, 128, 256), (8, 32, 64)):
        for corr in (0.0, 0.5):
            common = torch.randn(1, batch, dim, dtype=torch.float64)
            residual = torch.randn(views, batch, dim, dtype=torch.float64)
            _check(corr**0.5 * common + (1 - corr) ** 0.5 * residual, corr)
