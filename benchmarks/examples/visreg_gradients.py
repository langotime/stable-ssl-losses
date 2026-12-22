"""Frozen VISReg image checkpoints. Run python -m benchmarks.examples.visreg_gradients with the vision group."""

from __future__ import annotations

import json
from statistics import median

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
    z: torch.Tensor, params: tuple[torch.Tensor, ...], seed: int, criterion: VISRegLoss
) -> dict[str, float]:
    x = z - z.mean(1, keepdim=True)
    s = x.norm(dim=1, keepdim=True) / z.size(1) ** 0.5
    std = s.clamp_min(1e-6)

    def shape(den):
        cost = sliced_wasserstein_2(
            x / den,
            num_slices=criterion.num_slices,
            generator=torch.Generator().manual_seed(seed),
        )
        return grad(cost, z, retain_graph=True)[0]

    frozen, live = shape(std.detach()), shape(std)
    scale = grad((std - 1).square().mean(), z, retain_graph=True)[0]
    loss = criterion(z, generator=torch.Generator().manual_seed(seed))
    full = grad(loss, z)[0]
    delta = frozen - live
    if s.min() > 1e-6:
        col_proj = x * ((x * frozen).sum(1, keepdim=True) / x.square().sum(1, keepdim=True))
        torch.testing.assert_close(delta, col_proj, atol=1e-8, rtol=1e-4)

    def propagate(g):
        return torch.cat([p.flatten() for p in grad(z, params, g, retain_graph=True)])

    d, a, change, total = map(propagate, (frozen, scale, delta, full))
    return {
        "min_std": s.detach().min().item(),
        "below_one": int((s < 1).sum()),
        "z_cos": cosine_similarity(frozen.flatten(), scale.flatten(), dim=0).item(),
        "z_ratio": (delta.norm() / frozen.norm()).item(),
        "params_cos": cosine_similarity(d, a, dim=0).item(),
        "params_full": (criterion.lamb * criterion.shape_weight * change.norm() / total.norm()).item(),
    }


def main() -> None:
    torch.set_num_threads(4)
    for dataset in ("imagenette", "galaxy10"):
        refs = [
            f"{dataset}-400ep/visreg-{preset}-l0p6-s{seed}/fp32-v1"
            for preset in ("111", "41")
            for seed in (42, 43)
        ]
        for handle in load(*refs):
            cfg = handle.run["resolved_config"]
            criterion = VISRegLoss(**cfg["loss_kwargs"])
            ck = handle.run["checkpoint"]
            weights = ensure_hf_file(
                ck["repo_id"],
                ck["path"],
                repo_type="model",
                revision=ck["hf_revision"],
                expected_sha256=ck["checkpoint_sha256"],
            )
            encoder = VisionJEPAEncoder(
                **{k: cfg[k] for k in ("arch", "img_size", "proj_dim", "proj_hidden_dim")}
            )
            encoder.load_state_dict(load_file(weights))
            proj = encoder.proj.train()
            for layer in proj.modules():
                if isinstance(layer, torch.nn.BatchNorm1d):
                    # Batch statistics, no buffer updates.
                    layer.track_running_stats = False
            # Fetch only the crops. Bank key discovery also downloads unrelated files.
            crops = load_file(handle._resolve_file("crops.safetensors"))["train/two_crop_cls_l12_post_ln"]
            order = torch.randperm(len(crops), generator=torch.Generator().manual_seed(1729))
            rows = []
            for i, ids in enumerate(order[: 16 * 256].split(256)):
                h = crops[ids]
                z = proj(h.flatten(0, 1)).view(256, 2, -1).transpose(0, 1)
                rows.append(measure(z, tuple(proj.parameters()), i, criterion))
            summary = {k: median(r[k] for r in rows) for k in ("z_cos", "z_ratio", "params_full")}
            summary["min_std"] = min(r["min_std"] for r in rows)
            summary["below_one"] = sum(r["below_one"] for r in rows)
            summary["both_negative"] = sum(r["z_cos"] < 0 and r["params_cos"] < 0 for r in rows)
            print(json.dumps({"ref": handle.ref, **summary}), flush=True)


if __name__ == "__main__":
    main()
