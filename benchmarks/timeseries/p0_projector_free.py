"""Projector-Free & d1-Free Time-Series P0 Runner (Steps 0, 1, 2, 3 on Native LeJEPA / LeNEPA).

Executes the full 3-step parity extension of Time-Series P0 (`D = 256`, `B = 256`, `V = 3`,
`5,000` updates, seeds `[42, 43]`) using `model.proj = nn.Identity()` on top of the exact
`langotime/lenepa-milets-2026` (`cafefdb`) encoder initialization, `Streams`, masks, frozen
feature extraction (`L0..L8`, `last`, `recent`, `event`, `difference`), and 34-task CPU
evaluation (`lenepa_pilot.p0.replay` / `lenepa_pilot.p0.bank` + `benchmarks.timeseries.paired`).

Modes:
  - ``smoke``: fast CPU verification of all 11 arms (dim=32, depth=2, forward/backward + metrics + extraction)
  - ``profile``: 180-step timing + memory check on Mixed seed 42
  - ``step1``: 2-seed Mixed screen across 11 projector-free arms (22 runs, ~1.3 H100-h)
  - ``step2``: CPU evaluation of all 34 P0 tasks (`--eval-split dev` for leak-free Step 3 finalist
    selection; `--eval-split final` for final test bank scoring + paired bootstrap against published P0)
  - ``step3``: Synthetic + Real regime runs (seeds 42, 43) for dev-selected top finalists + direct MMSE-LW

PYTHONPATH must put ``stable-ssl-losses`` first and ``lenepa-milets-2026`` second.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from losses import build_loss

STEP1_ARMS: dict[str, tuple[str, dict[str, Any]]] = {
    "mmse_lw_direct": ("mmse_lw", {"shrink": True}),
    "sigreg_direct": ("sigreg", {"lamb": 0.02, "num_slices": 256, "t_max": 3.0, "n_global": 1}),
    "split_camr_half": ("split_camr", {"split_ratio": 0.5, "diversity": "jamr"}),
    "split_camr_quarter": ("split_camr", {"split_ratio": 0.25, "diversity": "jamr"}),
    "split_camr_unsplit": ("split_camr", {"split_ratio": 1.0, "diversity": "jamr"}),
    "split_camr_xview": ("split_camr", {"split_ratio": 0.5, "diversity": "xview_cos"}),
    "split_soft_nsr_quarter": ("split_soft_nsr", {"split_ratio": 0.25, "rank_normalize": True}),
    "split_ai_camr_radii": ("split_ai_camr", {"split_ratio": 0.5, "pair_radii": True, "rank_normalize": True}),
    "dual_spectral_camr": ("dual_spectral_camr", {}),
    "xfit_rel_sg": ("xfit_reliability", {"weighting": "sg"}),
    "xfit_rel_rank": ("xfit_reliability", {"weighting": "rank"}),
    "kb_lmi": ("kb_lmi", {}),
    "kb_lmi_precenter": ("kb_lmi", {"pre_center": True}),
    "kb_lmi_k64": ("kb_lmi", {"pre_center": True, "max_modes": 64}),
    "kb_ifr": ("kb_ifr", {}),
    "kb_erhd": ("kb_erhd", {}),
    "infonce_direct": ("infonce", {"temperature": 0.1}),
    "split_soft_nsr_unsplit": ("split_soft_nsr", {"split_ratio": 1.0, "rank_normalize": True}),
    # Analytical zero-sweep Matryoshka (Nested-MMSE-LW on nested Q_{128}, prefixes (64,96,128)) + Q_64 control
    "mmse_lw_q64": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": 64,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
    ),
    "nested_mmse_q_auto": (
        "frozen_orth",
        {
            "base_loss": "nested_mmse_lw",
            "out_dim": "auto",
            "num_heads": 4,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {
                "shrink": True,
                "prefix_weighting": "trace",
                "shared_shrinkage": True,
                "per_block_target": True,
            },
        },
    ),
    "mmse_lw_q_auto": (
        "frozen_orth",
        {
            "base_loss": "mmse_lw",
            "out_dim": "auto",
            "num_heads": 4,
            "nested_basis": True,
            "basis_seed": "per_seed",
            "base_kwargs": {"shrink": True},
        },
    ),
}

REGIME_COUNTS: dict[str, list[int]] = {
    "mixed": [80, 48, 128],
    "synthetic": [160, 96, 0],
    "real": [0, 0, 256],
}


def _spec_sha(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def build_p0_pf_configs(
    *,
    arms: list[str],
    regimes: list[str],
    seeds: list[int],
    steps: int = 5000,
    snapshots: list[int] | None = None,
) -> list[dict[str, Any]]:
    snaps = [625, 2500, 5000] if snapshots is None else list(snapshots)
    cfgs: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            if arm not in STEP1_ARMS:
                raise ValueError(f"Unknown arm={arm!r}; valid={sorted(STEP1_ARMS)}")
            loss_name, raw_kwargs = STEP1_ARMS[arm]
            kwargs = dict(raw_kwargs)
            if kwargs.get("basis_seed") == "per_seed":
                kwargs["basis_seed"] = 10000 + int(seed)
            elif kwargs.get("basis_seed") == "swap_seed":
                kwargs["basis_seed"] = 10000 + (43 if int(seed) == 42 else 42)
            for regime in regimes:
                if regime not in REGIME_COUNTS:
                    raise ValueError(f"Unknown regime={regime!r}")
                entry = {
                    "id": f"{seed}-{arm}-{regime}",
                    "arm": arm,
                    "seed": int(seed),
                    "name": loss_name,
                    "kwargs": dict(kwargs),
                    "projector": "identity",
                    "regime": regime,
                    "counts": list(REGIME_COUNTS[regime]),
                    "steps": int(steps),
                    "snapshots": snaps,
                }
                entry["spec"] = _spec_sha(entry)
                cfgs.append(entry)
    return cfgs


def create_projector_free_lejepa(cfg: dict[str, Any], device: str, *, small: bool = False) -> nn.Module:
    """Create LeJEPA with bit-identical backbone init to P0, then replace head with Identity."""
    from models.stable_ssl import build_model

    torch.manual_seed(cfg["seed"])
    model = build_model("lejepa", "sigreg", dim=32 if small else 256, depth=2 if small else 8)
    # Replace 256 -> LN -> 64 projector with Identity AFTER backbone init so backbone weights match P0.
    model.proj = nn.Identity()
    model.view_loss = build_loss(cfg["name"], **cfg["kwargs"])
    torch.manual_seed(10000 + cfg["seed"])
    return model.to(device)


def run_arm_with_identity_proj(
    cfg: dict[str, Any],
    pools: list[torch.Tensor],
    dev: tuple,
    out_dir: Path,
    device: str,
    mode: str,
    *,
    small: bool = False,
) -> dict[str, Any]:
    """Execute one P0 arm via lenepa_pilot.p0.train.run with projector-free model factory patched in."""
    import lenepa_pilot.p0.train as p0_train

    orig_create = p0_train.create
    p0_train.create = lambda c, d, s=False: create_projector_free_lejepa(c, d, small=s)
    try:
        return p0_train.run(cfg, pools, dev, out_dir, device, mode, small=small)
    finally:
        p0_train.create = orig_create


def run_smoke() -> None:
    """Fast CPU smoke verifying projector-free LeJEPA forward/backward/metrics/extraction on all 11 arms."""
    import lenepa_pilot.p0.train as p0_train
    from lenepa_pilot.p0.protocol import frozen, masks

    for arm in STEP1_ARMS:
        cfg = build_p0_pf_configs(arms=[arm], regimes=["mixed"], seeds=[42], steps=4, snapshots=[4])[0]
        if isinstance(cfg["kwargs"].get("out_dim"), int) and cfg["kwargs"]["out_dim"] > 32:
            cfg["kwargs"]["out_dim"] = 16
        model = create_projector_free_lejepa(cfg, "cpu", small=True)
        opt = model.get_optimizer(fused=False)
        x = torch.randn(16, 1, 512)
        rng = np.random.default_rng(42)
        m = masks(rng, 16)
        h, _ = model.visible_views(x, m)
        assert h.shape == (3, 16, 32), f"Unexpected view shape {tuple(h.shape)}"
        loss, metrics = model.view_loss(h, return_metrics=True)
        assert torch.isfinite(loss), f"Non-finite loss for {arm}"
        assert all(torch.isfinite(v) for v in metrics.values()), f"Non-finite metrics for {arm}"
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        assert torch.isfinite(gn)
        opt.step()
        with torch.no_grad():
            rep = frozen(model, x[:4])
            assert rep["L2"].shape == (4, 32) and rep["projection"].shape == (4, 32)
        print(f"[p0-pf:smoke] OK {arm} loss={float(loss.item()):.4f} grad={float(gn):.4f}", flush=True)
    assert hasattr(p0_train, "run")


def paired_compare_projector_free(
    *,
    results_dir: Path,
    published_results_dir: Path | None,
    out_json: Path,
    draws: int = 2000,
) -> dict[str, Any]:
    """Compute paired cluster-bootstrap summary of projector-free arms vs classic, random, and published P0."""
    from benchmarks.timeseries.paired import bootstrap, contribution, interval

    arm_dirs: dict[str, Path] = {}
    for p in sorted(results_dir.glob("*/scores.json")):
        arm_dirs[p.parent.name] = p.parent
    if published_results_dir is not None and published_results_dir.is_dir():
        for p in sorted(published_results_dir.glob("*/scores.json")):
            key = f"pub/{p.parent.name}"
            if p.parent.name not in arm_dirs:
                arm_dirs[key] = p.parent

    if not arm_dirs:
        raise RuntimeError(f"No scores.json directories found under {results_dir}")

    # Load primary L8 scores and per-task point estimates across all discovered arms
    records: dict[str, dict[str, Any]] = {}
    task_names: set[str] = set()
    for name, d in arm_dirs.items():
        sc = json.loads((d / "scores.json").read_text())
        records[name] = sc
        for t in sc.get("scores", sc.get("tasks", {})):
            task_names.add(t)

    # Summarize L8 primary metrics per arm and paired deltas vs random-42/43 & published mmse_lw/sigreg
    per_arm: dict[str, dict[str, Any]] = {}
    for name, sc in sorted(records.items()):
        tasks = sc.get("scores", sc.get("tasks", {}))
        t_summary: dict[str, float] = {}
        for t, body in sorted(tasks.items()):
            # Pick L8 mean primary score (or classic feature score for classic control)
            if "L8" in body and isinstance(body["L8"], dict):
                l8 = body["L8"]
                metric_val = (
                    l8.get("macro_f1")
                    if t == "rare"
                    else l8.get("accuracy", l8.get("mae", l8.get("score", l8.get("value"))))
                )
            elif "classic" in body and isinstance(body["classic"], dict):
                cl = body["classic"]
                metric_val = cl.get("macro_f1") if t == "rare" else cl.get("accuracy", cl.get("mae", cl.get("score")))
            else:
                metric_val = body.get("score")
            if metric_val is not None:
                t_summary[t] = float(metric_val)
        per_arm[name] = {
            "final": bool(sc.get("final", False)),
            "n_tasks": len(t_summary),
            "tasks": t_summary,
        }

    # Exact paired cluster bootstrap on shared prediction npz files against reference arms
    paired_deltas: dict[str, dict[str, dict[str, list[float]]]] = {}
    pf_names = [n for n in sorted(arm_dirs) if not n.startswith("pub/") and n not in ("classic", "random-42", "random-43")]
    for pf_name in pf_names:
        seed_prefix = pf_name.split("-")[0]
        refs = [
            r
            for r in (
                f"random-{seed_prefix}",
                f"pub/{seed_prefix}-mmse_lw-mixed",
                f"pub/{seed_prefix}-sigreg-mixed",
                f"pub/{seed_prefix}-shared_gaussianization-mixed",
                f"{seed_prefix}-mmse_lw_direct-mixed",
                f"{seed_prefix}-mmse_lw_q64-mixed",
                f"{seed_prefix}-mmse_lw_q_auto-mixed",
            )
            if r in arm_dirs and r != pf_name
        ]
        pf_dir = arm_dirs[pf_name]
        paired_deltas[pf_name] = {}
        for ref in refs:
            ref_dir = arm_dirs[ref]
            ref_out: dict[str, list[float]] = {}
            for t in sorted(task_names):
                f_pf = pf_dir / f"{t}.pred.npz"
                f_ref = ref_dir / f"{t}.pred.npz"
                if not (f_pf.is_file() and f_ref.is_file()):
                    continue
                with np.load(f_pf) as a_pf, np.load(f_ref) as a_ref:
                    if "L8" not in a_pf or "L8" not in a_ref:
                        continue
                    c_pf = contribution(t, a_pf, "L8")
                    c_ref = contribution(t, a_ref, "L8")
                    groups = a_pf["groups"] if "groups" in a_pf else np.arange(len(c_pf))
                if len(c_pf) <= 1:
                    diff = float(c_pf[0] - c_ref[0])
                    ref_out[t] = [diff, diff, diff]
                else:
                    arr = np.stack([c_pf, c_ref], axis=0)
                    draws_b = bootstrap(arr, t, groups, draws=draws)
                    ref_out[t] = interval(draws_b[:, 0] - draws_b[:, 1])
            paired_deltas[pf_name][ref] = ref_out

    summary = {
        "n_arms_total": len(per_arm),
        "n_pf_arms": len(pf_names),
        "draws": int(draws),
        "per_arm": per_arm,
        "paired_deltas_L8": paired_deltas,
    }
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out_json)
    return summary


def evaluate_h1_h2_block_readout(
    *,
    matrix_dir: Path,
    tasks_dir: Path,
    out_json: Path,
    eval_split: str = "dev",
) -> dict[str, Any]:
    """Evaluate h1_inv (`:d_inv`) vs h2_free (`d_inv:`) vs full 256d on L8 for UCR, sine, and rare."""
    from lenepa_pilot.p0.replay import classification as is_cls
    from lenepa_pilot.p0.replay import readout as p0_readout
    from lenepa_pilot.p0.replay import scores as p0_scores

    info = json.loads((tasks_dir / "tasks.json").read_text())
    meta = info.get("tasks", info)
    all_tasks = sorted({k.split(".")[0] for k in meta})
    target_tasks = [t for t in all_tasks if t in ("rare", "sine_frequency_hz") or t.startswith("ucr_")]
    regs = (0.01, 0.1, 1.0, 10.0, 100.0)
    results: dict[str, Any] = {"eval_split": eval_split, "tasks": target_tasks, "arms": {}}

    for done_path in sorted(matrix_dir.glob("*/done.json")):
        arm_dir = done_path.parent
        cfg = json.loads(done_path.read_text()).get("config", {})
        split_ratio = float(cfg.get("kwargs", {}).get("split_ratio", 1.0))
        if not (0.0 < split_ratio < 1.0):
            continue
        bank = arm_dir / "features-5000"
        if not bank.is_dir():
            continue
        arm_name = arm_dir.name
        arm_out: dict[str, Any] = {"split_ratio": split_ratio, "tasks": {}}
        for task in target_tasks:
            fit_t = np.load(tasks_dir / f"{task}.fit.npz")
            dev_t = np.load(tasks_dir / f"{task}.dev.npz")
            ev_split_name = "dev" if eval_split == "dev" else "test"
            ev_t = dev_t if eval_split == "dev" else np.load(tasks_dir / f"{task}.test.npz")
            fit_f = np.load(bank / f"{task}.fit.npz")["L8"]
            dev_f = np.load(bank / f"{task}.dev.npz")["L8"]
            ev_f = dev_f if eval_split == "dev" else np.load(bank / f"{task}.test.npz")["L8"]
            if task.startswith("ucr_"):
                m_fit = np.ones(len(fit_f), dtype=bool)
                m_dev = np.ones(len(dev_f), dtype=bool)
                m_ev = np.ones(len(ev_f), dtype=bool)
            else:
                m_fit = np.load(tasks_dir / f"{task}.fit.keep.npy")
                m_dev = np.load(tasks_dir / f"{task}.dev.keep.npy")
                m_ev = np.load(tasks_dir / f"{task}.{ev_split_name}.keep.npy")
            fit_f, y_fit = fit_f[m_fit], fit_t["y"][m_fit]
            dev_f, y_dev, g_dev = dev_f[m_dev], dev_t["y"][m_dev], dev_t["group"][m_dev]
            ev_f, y_ev, g_ev = ev_f[m_ev], ev_t["y"][m_ev], ev_t["group"][m_ev]
            dim = fit_f.shape[1]
            d_inv = max(2, min(dim - 1, int(round(dim * split_ratio))))
            slices = {
                "full": slice(0, dim),
                "h1_inv": slice(0, d_inv),
                "h2_free": slice(d_inv, dim),
            }
            task_res: dict[str, Any] = {"d_inv": d_inv, "d_free": dim - d_inv}
            for bname, sl in slices.items():
                best_reg = 1.0
                best_key = -float("inf")
                for reg in regs:
                    pred_d, proba_d, _ = p0_readout(task, fit_f[:, sl], y_fit, dev_f[:, sl], reg=reg)
                    sc_d = p0_scores(task, y_dev, pred_d, g_dev, proba_d)
                    key_val = (
                        sc_d["macro_f1"]
                        if task == "rare"
                        else (sc_d["accuracy"] if is_cls(task) else -sc_d["mae"])
                    )
                    if key_val > best_key:
                        best_key = key_val
                        best_reg = reg
                pred_e, proba_e, _ = p0_readout(task, fit_f[:, sl], y_fit, ev_f[:, sl], reg=best_reg)
                sc_e = p0_scores(task, y_ev, pred_e, g_ev, proba_e)
                sc_e["selected_reg"] = best_reg
                task_res[bname] = sc_e
            arm_out["tasks"][task] = task_res
        results["arms"][arm_name] = arm_out

    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(out_json)
    return results


def run_step2_cpu_eval(
    *,
    matrix_dir: Path,
    tasks_dir: Path,
    controls_dir: Path,
    results_dir: Path,
    eval_split: str = "dev",
    published_results_dir: Path | None = None,
) -> None:
    """Run CPU evaluation of all completed P0 arms (`dev` for leak-free selection, `final` for test bank)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("PYTHONOPTIMIZE", None)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    done_arms = sorted(p.parent.name for p in matrix_dir.glob("*/done.json"))
    if not done_arms:
        raise RuntimeError(f"No completed arms found in {matrix_dir}")

    if eval_split == "dev":
        # Leak-free dev evaluation for selecting Step 3 finalists WITHOUT touching final test splits.
        from lenepa_pilot.p0.replay import evaluate as replay_evaluate

        dev_dir = results_dir / "dev"
        dev_dir.mkdir(parents=True, exist_ok=True)
        for name in done_arms:
            dest = dev_dir / name
            if (dest / "scores.json").is_file():
                print(f"[p0-pf:step2-dev] skip existing {name}", flush=True)
                continue
            bank = matrix_dir / name / "features-5000"
            if not bank.is_dir():
                raise RuntimeError(f"Missing features-5000 for {name}")
            print(f"[p0-pf:step2-dev] evaluating dev split for {name} ...", flush=True)
            replay_evaluate(tasks_dir, bank, dest, final=False)
        summary_path = dev_dir / "summary_dev.json"
        paired_compare_projector_free(
            results_dir=dev_dir,
            published_results_dir=None,
            out_json=summary_path,
            draws=1000,
        )
        h1h2_path = dev_dir / "h1_h2_block_readout_dev.json"
        evaluate_h1_h2_block_readout(
            matrix_dir=matrix_dir, tasks_dir=tasks_dir, out_json=h1h2_path, eval_split="dev"
        )
        print(f"[p0-pf:step2-dev] wrote dev selection summary -> {summary_path} & {h1h2_path}", flush=True)
        return

    # Final test evaluation via upstream bank.py (idempotent & strictly validates tasks/replay digests + -2500 snaps).
    targets = ["classic", "random-42", "random-43", *done_arms]
    for name in targets:
        cmd = [
            sys.executable,
            "-m",
            "lenepa_pilot.p0.bank",
            "--root",
            str(matrix_dir),
            "--tasks",
            str(tasks_dir),
            "--controls",
            str(controls_dir),
            "--out",
            str(results_dir),
            "--name",
            name,
        ]
        print(f"[p0-pf:step2-final] validating/evaluating {name} ...", flush=True)
        subprocess.run(cmd, env=env, check=True)

    summary_path = results_dir / "summary_final.json"
    paired_compare_projector_free(
        results_dir=results_dir,
        published_results_dir=published_results_dir,
        out_json=summary_path,
        draws=2000,
    )
    h1h2_path = results_dir / "h1_h2_block_readout_final.json"
    evaluate_h1_h2_block_readout(
        matrix_dir=matrix_dir, tasks_dir=tasks_dir, out_json=h1h2_path, eval_split="final"
    )
    print(f"[p0-pf:step2-final] completed {len(done_arms)} arms -> {summary_path} & {h1h2_path}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("smoke", "profile", "step1", "step2", "step3"),
        required=True,
    )
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--tasks", type=Path, default=None)
    parser.add_argument("--controls", type=Path, default=None)
    parser.add_argument("--published-results", "--published-results-dir", dest="published_results", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--eval-split", choices=("dev", "final"), default="dev")
    parser.add_argument("--extract-split", choices=("dev", "final"), default=None)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    if args.mode == "smoke":
        run_smoke()
        return

    if args.mode == "step2":
        assert args.out is not None and args.tasks is not None and args.controls is not None
        run_step2_cpu_eval(
            matrix_dir=args.out / "matrix",
            tasks_dir=args.tasks,
            controls_dir=args.controls,
            results_dir=args.results_dir or (args.out / "results"),
            eval_split=args.eval_split,
            published_results_dir=args.published_results,
        )
        return

    # Match published P0 precision contract exactly (no TF32 on H100 Conv1d / matmul).
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    assert args.train is not None and args.tasks is not None and args.out is not None
    import lenepa_pilot.p0.protocol as p0_proto
    import lenepa_pilot.p0.train as p0_train

    code_sha = os.environ.get("P0_CODE_SHA")
    if args.device == "cuda" and not code_sha:
        raise ValueError("Set P0_CODE_SHA to the staged source archive SHA256 before GPU execution")
    code_sha = code_sha or "local-cpu-dev"

    pools = p0_proto.load_train(args.train, args.device)
    dev = p0_train.get_dev(args.tasks, args.device)
    extract_split = args.extract_split or ("final" if args.mode in ("step1", "step3") else "dev")
    data = p0_train.arrays(args.tasks, extract_split)
    data_ids = [p0_train.sha(args.train / "train.json"), p0_train.sha(args.tasks / "tasks.json")]

    if args.mode == "profile":
        chosen = args.arms or list(STEP1_ARMS.keys())
        cfgs = build_p0_pf_configs(arms=chosen, regimes=["mixed"], seeds=[42], steps=180, snapshots=[180])
    elif args.mode == "step1":
        chosen = args.arms or list(STEP1_ARMS.keys())
        cfgs = build_p0_pf_configs(arms=chosen, regimes=["mixed"], seeds=args.seeds, steps=5000, snapshots=[625, 2500, 5000])
    else:  # step3: Synthetic + Real for dev-selected finalists
        chosen = args.arms or ["mmse_lw_direct", "split_camr_quarter", "xfit_rel_sg", "dual_spectral_camr"]
        cfgs = build_p0_pf_configs(
            arms=chosen, regimes=["synthetic", "real"], seeds=args.seeds, steps=5000, snapshots=[625, 2500, 5000]
        )

    matrix_root = args.out / ("profile" if args.mode == "profile" else "matrix")
    matrix_root.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for cfg in cfgs:
        cfg["data"] = list(data_ids)
        cfg["code"] = code_sha
        cfg["extract_split"] = extract_split
        arm_dir = matrix_root / cfg["id"]
        arm_dir.mkdir(parents=True, exist_ok=True)
        done_path = arm_dir / "done.json"
        if done_path.is_file():
            prior = json.loads(done_path.read_text())
            if prior.get("config") == cfg:
                print(f"[p0-pf:{args.mode}] skip verified completed {cfg['id']}", flush=True)
                continue
            raise RuntimeError(f"Mismatched prior config in {done_path}; refuse stale reuse")
        if (arm_dir / "failed.json").is_file():
            print(f"[p0-pf:{args.mode}] skip previously failed {cfg['id']}", flush=True)
            continue

        t0 = time.monotonic()
        print(f"[p0-pf:{args.mode}] running {cfg['id']} ...", flush=True)
        run_mode = "profile" if args.mode == "profile" else "train"
        try:
            if not (arm_dir / "completed.json").is_file():
                run_arm_with_identity_proj(cfg, pools, dev, arm_dir, args.device, run_mode)
            status = json.loads((arm_dir / "completed.json").read_text())
            assert status["config"] == cfg and status["mode"] == run_mode
            stages = (
                [180]
                if args.mode == "profile"
                else ([5000] if cfg["regime"] == "mixed" else [5000, 2500])
            )
            timings: dict[int, float] = {}
            for snap in stages:
                ckpt_file = arm_dir / f"model-{snap}.pt"
                digest = p0_train.sha(ckpt_file)
                assert status["snapshots"][str(snap)] == digest
                st = torch.load(ckpt_file, map_location="cpu", weights_only=True)
                assert st["config"] == cfg and st["step"] == snap
                m_eval = create_projector_free_lejepa(cfg, args.device, small=False)
                m_eval.load_state_dict(st["model"], strict=True)
                feat_dir = arm_dir / f"features-{snap}"
                info = p0_train.extract(m_eval, data, feat_dir, args.device, snap, digest, data_ids[1])
                timings[snap] = float(info["seconds"])
            elapsed = round(time.monotonic() - t0, 2)
            p0_train.atomic(
                done_path,
                {"elapsed": elapsed, "extraction": timings, "config": cfg},
            )
            print(f"[p0-pf:{args.mode}] DONE {cfg['id']} in {elapsed}s extraction={timings}", flush=True)
        except (FloatingPointError, RuntimeError, TimeoutError) as exc:
            if isinstance(exc, RuntimeError) and "non-finite" not in str(exc).lower() and "nan" not in str(exc).lower():
                raise
            err = {"id": cfg["id"], "error": str(exc), "config": cfg}
            p0_train.atomic(arm_dir / "failed.json", err)
            failures.append(cfg["id"])
            print(f"[p0-pf:{args.mode}] FAILED {cfg['id']}: {exc}", flush=True)

    if failures:
        print(f"[p0-pf:{args.mode}] completed with {len(failures)} failed arms: {failures}", flush=True)


if __name__ == "__main__":
    main()
