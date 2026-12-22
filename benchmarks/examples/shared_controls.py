"""Fixed synthetic controls before text training. Run as a module on CPU."""

import json
import statistics
import time
from itertools import combinations

import torch
from torch.nn.functional import normalize

from losses import build_loss
from losses._common import get_standard_normal_quantiles


def controls() -> dict:
    torch.manual_seed(42)
    out = {}
    for b in (16, 32, 128):
        q = get_standard_normal_quantiles(b, torch.device("cpu"))
        x = torch.randn(32768, b).sort().values
        out[f"grid_{b}"] = dict(
            optimal_scale=float((q * x).mean() / x.square().mean()),
            target_power=float(q.square().mean()),
            null_cost=float((q - x).square().mean()),
        )
    u = normalize(torch.randn(8, 4096, 64), dim=-1)
    out["iid"] = float(u.mean(0).square().sum(-1).mean())
    edges = list(combinations(range(8), 2))

    def pair_energy():
        return sum(
            float(u[[i, j]].mean(0).square().sum(-1).mean()) for i, j in edges
        ) / len(edges)

    out["pair_iid"] = pair_energy()
    u[1] = u[0]
    out["two_equal"] = float(u.mean(0).square().sum(-1).mean())
    out["pair"] = pair_energy()
    z = torch.randn(8, 32, 256, requires_grad=True)
    for name in ("shared_gaussianization", "shared_swd"):
        criterion = build_loss(name)

        def grad(x, criterion=criterion):
            return torch.autograd.grad(
                criterion(
                    x,
                    radius_generator=torch.Generator().manual_seed(1),
                    slice_generator=torch.Generator().manual_seed(2),
                ),
                z,
            )[0]

        g = torch.stack([grad(z[[i, j]]) for i, j in edges])
        mean = g.mean(0)
        full = grad(z)
        out[name] = dict(
            cosine=float(
                torch.nn.functional.cosine_similarity(
                    mean.flatten(), full.flatten(), dim=0
                )
            ),
            mean_edge_grad=float(mean.norm()),
            full_grad=float(full.norm()),
            edge_noise_rms=float((g - mean).square().sum() / len(edges)) ** 0.5,
        )
    for batch in (32, 128):
        out[f"profile_{batch}"] = _profile(
            torch.randn(8, batch, 256, requires_grad=True)
        )
    return out


def _profile(z: torch.Tensor) -> dict:
    out = {}
    for name in (
        "shared_gaussianization",
        "pair_sg",
        "shared_swd",
        "pair_shared_swd",
        "mmse_lw",
        "cc_pr",
    ):
        criterion = build_loss(name, **({"n_global": 2} if name == "cc_pr" else {}))
        elapsed = []
        saved = {}

        def pack(t, saved=saved):
            storage = t.untyped_storage()
            saved[storage.data_ptr()] = storage.nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            torch.autograd.grad(criterion(z), z)
        for _ in range(21):
            start = time.perf_counter()
            torch.autograd.grad(criterion(z), z)
            elapsed.append((time.perf_counter() - start) * 1000)
        out[name] = {
            "ms": statistics.median(elapsed[1:]),
            "saved_storage_bytes": sum(saved.values()),
        }
    return out


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2))
