"""Time MMSE-LW against its two-Cholesky autograd form and optional timm encoders.

GPU:   python -m benchmarks.examples.mmse_timing --encoder vit_base_patch16_224 vit_large_patch16_224
Smoke: python -m benchmarks.examples.mmse_timing --device cpu --dims 64 128 --batch 32 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median

import torch

from losses import MMSELWLoss
from losses._common import autocast_device_type, validate_views
from losses.covariance_snr import _cluster_lw_anova_cholesky


def two_cholesky(views: torch.Tensor) -> torch.Tensor:
    """Reference two-Cholesky objective differentiated through L_W and L_T."""
    _, _, dim = validate_views(views)
    with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
        l_w, _, _, l_t, _ = _cluster_lw_anova_cholesky(views, factor_noise=True)
        solved = torch.linalg.solve_triangular(l_t, l_w, upper=False)
        return ((solved * solved).sum() / float(dim)).to(dtype=torch.float32)


def _sync_device(device: torch.device) -> Callable[[], None]:
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def time_ms(step: Callable[[], None], device: torch.device, repeats: int, warmup: int = 5) -> float:
    """Median wall time per call after warm-up, synchronized on CUDA."""
    sync = _sync_device(device)
    times = []
    for i in range(warmup + repeats):
        sync()
        start = time.perf_counter()
        step()
        sync()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1e3)
    return median(times)


def time_loss(loss: Callable[[torch.Tensor], torch.Tensor], views: torch.Tensor, repeats: int) -> float:
    def step() -> None:
        loss(views.detach().requires_grad_()).backward()

    return time_ms(step, views.device, repeats)


def time_encoder(name: str, images: int, device: torch.device, repeats: int) -> float:
    """bf16 forward and backward on random images (backbone only, no projector/optimizer/DDP)."""
    import timm

    model = timm.create_model(name, num_classes=0).to(device).train()
    x = torch.randn(images, *model.default_cfg["input_size"], device=device)

    def step() -> None:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = model(x)
        out.float().square().mean().backward()

    return time_ms(step, device, repeats)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dims", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--batch", type=int, default=128, help="objects B on this device")
    parser.add_argument("--views", type=int, default=2, help="views V, so the encoder sees B * V images")
    parser.add_argument("--encoder", nargs="*", default=[], help="timm model names")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--out", type=Path, help="optional JSON output")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "mps":
        parser.error("MPS is not supported because MMSE-LW runs its Cholesky core in float64.")
    torch.manual_seed(42)
    encoders = {n: time_encoder(n, args.batch * args.views, device, args.repeats) for n in args.encoder}
    for name, ms in encoders.items():
        print(f"{name}: {ms:.1f} ms per forward and backward on {args.batch * args.views} images")

    criterion = MMSELWLoss()
    rows = []
    for dim in args.dims:
        views = torch.randn(1, args.batch, dim, device=device) + torch.randn(args.views, args.batch, dim, device=device)
        row = {
            "dim": dim,
            "mmse_lw_ms": time_loss(criterion, views, args.repeats),
            "two_cholesky_ms": time_loss(two_cholesky, views, args.repeats),
        }
        row["speedup"] = row["two_cholesky_ms"] / row["mmse_lw_ms"]
        # Isolated loss-to-backbone ratio (excludes projector, optimizer, DDP, and overlap).
        row["loss_to_backbone_ratio"] = {name: row["mmse_lw_ms"] / ms for name, ms in encoders.items()}
        rows.append(row)
        shares = "".join(f"  {name} {share:.1%} of backbone" for name, share in row["loss_to_backbone_ratio"].items())
        print(
            f"D={dim:<5} mmse_lw {row['mmse_lw_ms']:8.2f} ms  "
            f"two_cholesky {row['two_cholesky_ms']:8.2f} ms  "
            f"({row['speedup']:.2f}x){shares}"
        )

    result = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "batch": args.batch,
        "views": args.views,
        "repeats": args.repeats,
        "encoder_ms": encoders,
        "rows": rows,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
