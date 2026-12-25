"""Time MMSE-LW (dense fp64, row-space Shrunk Woodbury fp64, IEEE fp32, RandBlock) & audit fp32 accuracy.

GPU:     python -m benchmarks.examples.mmse_timing --frontier --device cuda --out timing_h100.json
CPU:     python -m benchmarks.examples.mmse_timing --frontier --device cpu --repeats 3 --out timing_cpu.json
Legacy:  python -m benchmarks.examples.mmse_timing --encoder vit_base_patch16_224 vit_large_patch16_224
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

import torch

from losses import MMSELWLoss, RandBlockMMSELWLoss
from losses._common import autocast_device_type, validate_views
from losses.covariance_snr import _cluster_lw_anova_cholesky


def two_cholesky(views: torch.Tensor) -> torch.Tensor:
    """Reference two-Cholesky objective differentiated through L_W and L_T."""
    _, _, dim = validate_views(views)
    with torch.amp.autocast(device_type=autocast_device_type(views), enabled=False):
        l_w, _, _, l_t, _ = _cluster_lw_anova_cholesky(views, factor_noise=True)
        solved = torch.linalg.solve_triangular(l_t, l_w, upper=False)
        return ((solved * solved).sum() / float(dim)).to(dtype=torch.float32)


def mmse_lw_ieee_fp32(
    views: torch.Tensor,
    *,
    shrink: bool = True,
    chol_floor_rel: float = 1e-6,
    chol_floor_abs: float = 1e-12,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dense single-Cholesky MMSE-LW in strict IEEE fp32 (caller must disable TF32 around fwd+bwd)."""
    n_views, bsz, dim = validate_views(views)
    dev_type = autocast_device_type(views)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        z = views.to(dtype=torch.float32)
        z = z - z[:1, :1].detach()
        z_bar = z.mean(dim=0)
        c_bd = z_bar - z_bar.mean(dim=0, keepdim=True)
        s_b = (c_bd.T @ c_bd) / float(bsz)
        s_b = 0.5 * (s_b + s_b.T)

        e_bvd = (z - z_bar.unsqueeze(0)).transpose(0, 1).contiguous()
        e_flat = e_bvd.reshape(bsz * n_views, dim)
        sigma_w = (e_flat.T @ e_flat) / float(bsz * (n_views - 1))
        sigma_w = 0.5 * (sigma_w + sigma_w.T)
        mu_w = torch.diagonal(sigma_w).mean()
        mu_det = mu_w.detach()

        if shrink:
            e_det = e_bvd.detach()
            gram_b = torch.bmm(e_det, e_det.transpose(1, 2))
            mean_wb = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)
            w_frob = sigma_w.detach().square().sum()
            delta_sq = (w_frob - float(dim) * mu_det.square()).clamp_min(0.0)
            pi_hat = (mean_wb - w_frob).clamp_min(0.0) / float(bsz - 1)
            delta_tol = (1e-12 * float(dim) * mu_det.square()).clamp_min(1e-20)
            deg = (delta_sq <= delta_tol) | (mu_det <= chol_floor_abs)
            alpha_lw = torch.where(
                deg,
                torch.ones((), device=z.device, dtype=torch.float32),
                (pi_hat / delta_sq.clamp_min(1e-20)).clamp(0.0, 1.0),
            )
        else:
            alpha_lw = torch.zeros((), device=z.device, dtype=torch.float32)

        eye_d = torch.eye(dim, device=z.device, dtype=torch.float32)
        sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * mu_w * eye_d
        eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))

        jitter = float(chol_floor_rel)
        retries = 0
        l_t = eye_d
        for attempt in range(max_chol_retries + 2):
            last = attempt == max_chol_retries + 1
            eps = 1e-3 * eps_scale + 1e-5 if last else jitter * eps_scale
            total = sigma_w_base + eps * eye_d + s_b
            l_t, info = torch.linalg.cholesky_ex(total, check_errors=last)
            if not bool((info != 0).item()):
                retries = attempt
                break
            jitter *= 10.0

        y_db = torch.linalg.solve_triangular(l_t, c_bd.mT, upper=False)
        loss = 1.0 - (y_db * y_db).sum() / float(bsz * dim)
        return loss, {"alpha_lw": float(alpha_lw.item()), "chol_retry_count": float(retries)}


def _sync_device(device: torch.device) -> Callable[[], None]:
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    return lambda: None


def time_ms(step: Callable[[], None], device: torch.device, repeats: int, warmup: int = 3) -> float:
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


def run_fp32_numerical_audit(device: torch.device) -> list[dict[str, Any]]:
    """Quantify fp64 dense vs fp64 row-space Woodbury vs IEEE fp32 across controlled spectra."""
    rows: list[dict[str, Any]] = []
    # Use B=32,V=4,D=256 (BV-1 < D) for shrink=True and B=64,V=4,D=128 (full-rank W) for shrink=False.
    for shrink, bsz, n_views, dim in ((True, 32, 4, 256), (False, 64, 4, 128)):
        for kappa in (1e1, 1e3, 1e5, 1e7):
            gen = torch.Generator(device="cpu").manual_seed(100 + int(shrink) * 10 + int(torch.log10(torch.tensor(kappa)).item()))
            scales = torch.logspace(0.0, -0.5 * float(torch.log10(torch.tensor(kappa)).item()), dim, dtype=torch.float64)
            sig = torch.randn((1, bsz, dim), generator=gen, dtype=torch.float64) * scales.view(1, 1, dim)
            noi = torch.randn((n_views, bsz, dim), generator=gen, dtype=torch.float64) * (0.2 * scales.view(1, 1, dim))
            base = (sig + noi).to(device=device, dtype=torch.float32)

            z64 = base.double()
            z_bar = z64.mean(0)
            c = z_bar - z_bar.mean(0, keepdim=True)
            e = (z64 - z_bar.unsqueeze(0)).reshape(-1, dim)
            sw = (e.T @ e) / float(bsz * (n_views - 1))
            sb = (c.T @ c) / float(bsz)

            x_d = base.clone().requires_grad_(True)
            l_d, m_d = MMSELWLoss(shrink=shrink, solver="dense")(x_d, return_metrics=True)
            l_d.backward()
            g_d = x_d.grad.detach().double()

            alpha_val = float(m_d["alpha_lw"].item())
            mu_val = float(m_d["mu_w"].item())
            t_eff = (1.0 - alpha_val) * sw + (alpha_val * mu_val + 1e-12 * max(mu_val, 1e-30)) * torch.eye(dim, device=device, dtype=torch.float64) + sb
            eigs = torch.linalg.eigvalsh(0.5 * (t_eff + t_eff.T))
            factored_kappa = float((eigs.max() / eigs.min().clamp_min(1e-30)).item())

            row_eligible = (n_views * bsz - 1) <= dim
            if row_eligible:
                x_r = base.clone().requires_grad_(True)
                l_r, m_r = MMSELWLoss(shrink=shrink, solver="row")(x_r, return_metrics=True)
                l_r.backward()
                g_r = x_r.grad.detach().double()
                loss_row_val: float | None = float(l_r.item())
                row_loss_err: float | None = abs(loss_row_val - float(l_d.item()))
                row_grad_err: float | None = float((g_r - g_d).norm().item()) / float(g_d.norm().clamp_min(1e-30).item())
                row_retries: float | None = float(m_r["chol_retry_count"].item())
            else:
                loss_row_val = row_loss_err = row_grad_err = row_retries = None

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                x_32 = base.clone().requires_grad_(True)
                l_32, m_32 = mmse_lw_ieee_fp32(x_32, shrink=shrink)
                l_32.backward()
                g_32 = x_32.grad.detach().double()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            g_norm = float(g_d.norm().clamp_min(1e-30).item())
            rec = {
                "shrink": shrink,
                "B": bsz,
                "V": n_views,
                "D": dim,
                "nominal_kappa": kappa,
                "factored_kappa_T": factored_kappa,
                "alpha_lw": alpha_val,
                "loss_dense_fp64": float(l_d.item()),
                "loss_row_fp64": loss_row_val,
                "loss_ieee_fp32": float(l_32.item()),
                "row_loss_abs_err": row_loss_err,
                "row_grad_rel_err": row_grad_err,
                "fp32_loss_abs_err": abs(float(l_32.item()) - float(l_d.item())),
                "fp32_grad_rel_err": float((g_32 - g_d).norm().item()) / g_norm,
                "dense_retries": float(m_d["chol_retry_count"].item()),
                "row_retries": row_retries,
                "fp32_retries": float(m_32["chol_retry_count"]),
                "fp32_grad_finite": bool(torch.isfinite(g_32).all().item()),
            }
            rows.append(rec)
            row_msg = f"{row_grad_err:.2e}" if row_grad_err is not None else "   n/a  "
            print(
                f"[audit shrink={str(shrink):5s} B={bsz} D={dim} kappa={kappa:>5.0e} eff_k={factored_kappa:>8.1e}] "
                f"row_grad_err={row_msg}  "
                f"fp32_grad_err={rec['fp32_grad_rel_err']:.2e} (retries={int(rec['fp32_retries'])})"
            )
    return rows


def run_frontier_benchmark(device: torch.device, repeats: int) -> dict[str, Any]:
    """Run H10a/H10b timing grid across (B, V, D) + fp32 numerical audit."""
    torch.manual_seed(42)
    configs = [
        (32, 2, [256, 512, 1024, 2048, 4096]),
        (32, 4, [256, 512, 1024, 2048, 4096]),
        (128, 2, [256, 512, 1024, 2048, 4096]),
        (128, 4, [256, 512, 1024, 2048, 4096]),
    ]
    if device.type == "cuda":
        configs[0][2].append(8192)
        configs[2][2].append(8192)

    crit_dense = MMSELWLoss(shrink=True, solver="dense")
    crit_row = MMSELWLoss(shrink=True, solver="row")
    crit_rb32 = RandBlockMMSELWLoss(block_dim=32, shrink=True)
    timing_rows: list[dict[str, Any]] = []

    for regime in ("anisotropic", "full_shrink"):
        for bsz, n_views, dims in configs:
            for dim in dims:
                if device.type == "cpu" and dim >= 4096 and bsz == 128:
                    continue
                if regime == "full_shrink" and (n_views * bsz - 1) > dim:
                    continue
                if regime == "anisotropic":
                    # Anisotropic power-law noise spectrum gives 0 < alpha_lw < 1 (general (BV-1)x(BV-1) branch).
                    scales = torch.logspace(0.0, -1.5, dim, device=device)
                    views = torch.randn(1, bsz, dim, device=device) * scales + 0.3 * torch.randn(
                        n_views, bsz, dim, device=device
                    ) * scales
                else:
                    # Pure isotropic noise hits alpha_lw = 1.0 (fast (B-1)x(B-1) branch).
                    views = torch.randn(1, bsz, dim, device=device) + 0.3 * torch.randn(
                        n_views, bsz, dim, device=device
                    )
                _, meta_check = crit_dense(views, return_metrics=True)
                alpha_val = float(meta_check["alpha_lw"].item())
                ms_dense = time_loss(crit_dense, views, repeats)
                ms_row = time_loss(crit_row, views, repeats) if (n_views * bsz - 1) <= dim else None
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    ms_fp32 = time_loss(lambda x: mmse_lw_ieee_fp32(x, shrink=True)[0], views, repeats)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                ms_rb32 = time_loss(crit_rb32, views, repeats)
                row = {
                    "regime": regime,
                    "alpha_lw": alpha_val,
                    "full_shrink_branch": alpha_val >= 1.0,
                    "B": bsz,
                    "V": n_views,
                    "D": dim,
                    "bv_minus_1": n_views * bsz - 1,
                    "dense_fp64_ms": ms_dense,
                    "row_woodbury_fp64_ms": ms_row,
                    "dense_ieee_fp32_ms": ms_fp32,
                    "randblock32_fp64_ms": ms_rb32,
                    "row_speedup_vs_dense": (ms_dense / ms_row) if ms_row is not None else None,
                    "fp32_speedup_vs_dense": ms_dense / ms_fp32,
                    "rb32_speedup_vs_dense": ms_dense / ms_rb32,
                }
                timing_rows.append(row)
                row_s = f"{ms_row:7.2f} ms ({ms_dense/ms_row:5.2f}x)" if ms_row is not None else "   n/a (BV-1>D)  "
                print(
                    f"[{regime[:4]} a={alpha_val:.2f}] B={bsz:<3} V={n_views} D={dim:<4}  dense64={ms_dense:7.2f}ms  "
                    f"woodbury64={row_s}  fp32={ms_fp32:7.2f}ms ({ms_dense/ms_fp32:4.2f}x)  "
                    f"rb32={ms_rb32:6.2f}ms ({ms_dense/ms_rb32:5.2f}x)"
                )

    audit_rows = run_fp32_numerical_audit(device)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__,
        "repeats": repeats,
        "timing_rows": timing_rows,
        "fp32_audit_rows": audit_rows,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--frontier", action="store_true", help="Run H10a/H10b Woodbury + fp32 + RandBlock suite")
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

    if args.frontier:
        result = run_frontier_benchmark(device, args.repeats)
    else:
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
