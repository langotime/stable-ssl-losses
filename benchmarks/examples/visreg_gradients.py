"""Frozen VISReg image checkpoints. Run python -m benchmarks.examples.visreg_gradients with the vision group."""

from __future__ import annotations

import json

import torch
from safetensors.torch import load_file
from torch.autograd import grad
from torch.nn.functional import cosine_similarity

from benchmarks.bank import load
from benchmarks.common.artifacts import ensure_hf_file
from benchmarks.vision.model import VisionJEPAEncoder
from losses import VISRegLoss
from losses._common import sliced_wasserstein_2


def measure(
    z: torch.Tensor, inputs: tuple[torch.Tensor, ...], seed: int, criterion: VISRegLoss
) -> dict[str, float]:
    x = z - z.mean(1, keepdim=True)
    s = x.norm(dim=1, keepdim=True) / z.size(1) ** 0.5
    std = s.clamp_min(1e-6)

    def shape(den):
        cost = sliced_wasserstein_2(
            x / den, num_slices=criterion.num_slices, generator=torch.Generator().manual_seed(seed)
        )
        return grad(cost, z, retain_graph=True)[0]

    frozen, live = shape(std.detach()), shape(std)
    smooth = (s.square() + 1e-12).sqrt()
    scale = grad((std - 1).square().mean(), z, retain_graph=True)[0]
    loss = criterion(z, generator=torch.Generator().manual_seed(seed))
    full = grad(loss, z)[0]
    delta = frozen - live
    if s.min() > 1e-6:
        radial = x * ((x * frozen).sum(1, keepdim=True) / x.square().sum(1, keepdim=True))
        torch.testing.assert_close(delta, radial, atol=1e-8, rtol=1e-4)
    q = torch.quantile(s.detach(), torch.tensor([0.01, 0.05, 0.5]))
    result = {
        "p01": q[0].item(),
        "p05": q[1].item(),
        "median": q[2].item(),
        "min_std": s.detach().min().item(),
        "below_floor": int((s < 1e-6).sum()),
        "smooth_change": max(
            ((shape(den) - ref).norm() / ref.norm()).item()
            for den, ref in ((smooth.detach(), frozen), (smooth, live))
        ),
    }

    # Compare component and full gradients at the output, input and weights of the projector.
    def propagate(g):
        h, *params = grad(z, inputs, g, retain_graph=True)
        return g.flatten(), h.flatten(), torch.cat([p.flatten() for p in params])

    groups = zip(*map(propagate, (frozen, delta, scale, full)), strict=True)
    for name, (d, change, a, total) in zip(("z", "cls", "params"), groups, strict=True):
        result[name + "_ratio"] = (change.norm() / d.norm()).item()
        result[name + "_full"] = (criterion.lamb * criterion.shape_weight * change.norm() / total.norm()).item()
        result[name + "_cos"] = cosine_similarity(d, a, dim=0).item()
    return result


def main() -> None:
    torch.set_num_threads(4)
    for dataset in ("imagenette", "galaxy10"):
        refs = [
            f"{dataset}-400ep/visreg-{preset}-l0p6-s{seed}/fp32-v1" for preset in ("111", "41") for seed in (42, 43)
        ]
        for handle in load(*refs):
            criterion = VISRegLoss(**handle.run["resolved_config"]["loss_kwargs"])
            ck = handle.run["checkpoint"]
            weights = ensure_hf_file(
                ck["repo_id"],
                ck["path"],
                repo_type="model",
                revision=ck["hf_revision"],
                expected_sha256=ck["checkpoint_sha256"],
            )
            encoder = VisionJEPAEncoder()
            encoder.load_state_dict(load_file(weights))
            proj = encoder.proj
            for layer in proj.modules():
                if isinstance(layer, torch.nn.BatchNorm1d):
                    # Batch statistics, no buffer updates.
                    layer.track_running_stats = False
            crops = load_file(handle._resolve_file("crops.safetensors"))["train/two_crop_cls_l12_post_ln"]
            order = torch.randperm(len(crops), generator=torch.Generator().manual_seed(1729))
            for i, ids in enumerate(order[: 16 * 256].split(256)):
                h = crops[ids].requires_grad_()
                z = proj(h.flatten(0, 1)).view(256, 2, -1).transpose(0, 1)
                row = measure(z, (h, *proj.parameters()), i, criterion)
                print(json.dumps(dict(ref=handle.ref, batch=i, **row)), flush=True)


if __name__ == "__main__":
    main()
