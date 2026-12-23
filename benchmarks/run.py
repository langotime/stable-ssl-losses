"""Unified CLI for running and verifying stable-ssl-losses benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from benchmarks.bank import EXPERIMENTS_ROOT
from benchmarks.common.artifacts import ensure_hf_file, load_manifest
from benchmarks.common.results import save_run_result

CONFIGS_PATH = Path(__file__).parent / "configs" / "presets.yaml"
MANIFEST_PATH = Path(__file__).parent / "manifests" / "artifacts.json"


def _resolve_hf_vision_checkpoint(
    checkpoint_name: str, *, cache_dir: Path | None, offline: bool
) -> Path:
    # Support either '<exp>/<run>' (e.g. 'imagenette-400ep/sigreg-l0p02-s42') or legacy 'imagenette-sigreg-l0p02-s42'
    if "/" in checkpoint_name:
        exp_id, run_id = checkpoint_name.split("/", 1)
    else:
        exp_id = "imagenette-400ep"
        run_id = checkpoint_name.removeprefix("imagenette-")
    run_json = EXPERIMENTS_ROOT / exp_id / run_id / "run.json"
    if not run_json.is_file():
        raise FileNotFoundError(f"Run manifest not found for checkpoint {checkpoint_name!r}: {run_json}")
    ckpt = json.loads(run_json.read_text())["checkpoint"]
    repo_id = ckpt["repo_id"]
    revision = ckpt["hf_revision"]
    weights_path = ckpt["path"]
    cfg_path = str(Path(weights_path).parent / "config.json")
    st_path = ensure_hf_file(
        repo_id,
        weights_path,
        repo_type="model",
        revision=revision,
        expected_sha256=ckpt["checkpoint_sha256"],
        cache_dir=cache_dir,
        offline=offline,
        require_sha256=True,
    )
    ensure_hf_file(
        repo_id,
        cfg_path,
        repo_type="model",
        revision=revision,
        cache_dir=cache_dir,
        offline=offline,
    )
    return st_path.parent


def _resolve_hf_text_corpus(*, cache_dir: Path | None, offline: bool) -> Path:
    manifest = load_manifest(MANIFEST_PATH)["text_datasets"]["corpus"]
    filename = "paraphrase_corpus.parquet"
    expected_sha = manifest.get("file_sha256", {}).get(filename)
    return ensure_hf_file(
        manifest["repo_id"],
        filename,
        repo_type="dataset",
        revision=manifest["revision"],
        expected_sha256=expected_sha,
        cache_dir=cache_dir,
        offline=offline,
    )


def _resolve_hf_text_anchors(split: str, *, cache_dir: Path | None, offline: bool) -> Path:
    manifest = load_manifest(MANIFEST_PATH)["text_datasets"]["frozen_anchors"]
    filename = f"ts_anchors_{split}.npz"
    expected_sha = manifest.get("file_sha256", {}).get(filename)
    return ensure_hf_file(
        manifest["repo_id"],
        filename,
        repo_type="dataset",
        revision=manifest["revision"],
        expected_sha256=expected_sha,
        cache_dir=cache_dir,
        offline=offline,
    )


def _load_presets() -> dict[str, Any]:
    return yaml.safe_load(CONFIGS_PATH.read_text())


def _print_dry_run(suite: str, preset_name: str, preset: dict[str, Any]) -> None:
    info = {
        "dry_run": True,
        "suite": suite,
        "preset": preset_name,
        "description": preset.get("description", ""),
        "estimated_compute": preset.get("estimated_compute", "unspecified"),
        "required_downloads": preset.get("required_downloads", []),
        "runs": preset.get("runs", []),
    }
    print(json.dumps(info, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run",
        description="Vision, text and time-series SSL benchmark runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_smoke = sub.add_parser("smoke", help="Run fast Tier-0 CPU end-to-end smoke across Vision and Text suites.")
    p_smoke.add_argument("--output-dir", type=Path, default=None)

    for suite_name in ("vision", "text", "timeseries"):
        ps = sub.add_parser(suite_name, help=f"Run {suite_name} benchmark presets or single arms.")
        ps.add_argument("--preset", type=str, required=True, help="Preset name in benchmarks/configs/presets.yaml")
        ps.add_argument("--arm", type=str, default=None, help="Run only one named arm from the preset")
        ps.add_argument("--seed", type=int, default=None, help="Override seed")
        ps.add_argument("--dry-run", action="store_true", help="Print downloads, budget, and planned runs without executing")
        ps.add_argument("--smoke", action="store_true", help="Shrink run to fast synthetic CPU smoke")
        ps.add_argument("--output", type=Path, default=None)
        if suite_name == "timeseries":
            ps.add_argument("--source", choices=("synthetic", "local", "mixed"), default="synthetic")
            ps.add_argument("--windows", type=Path)
            ps.add_argument("--steps", type=int, default=5000)
            ps.add_argument("--seconds", type=float, default=3000)
            ps.add_argument("--save-checkpoint-dir", type=Path)
            ps.add_argument("--resume", action="store_true")
            continue
        ps.add_argument("--activation-checkpointing", action="store_true", help="Enable activation checkpointing (preferred over grad accumulation on 24 GB GPUs)")
        ps.add_argument("--grad-accum-steps", type=int, default=1)
        ps.add_argument("--allow-grad-accum-mismatch", action="store_true")
        ps.add_argument("--cache-dir", type=Path, default=None)
        ps.add_argument("--offline", action="store_true")
        if suite_name == "vision":
            ps.add_argument("--replay-checkpoint-dir", type=Path, default=None)
            ps.add_argument(
                "--hf-checkpoint",
                type=str,
                default=None,
                help="Auto-download a pinned safetensors checkpoint by name (e.g. imagenette-logdet-snr-s42)",
            )
            ps.add_argument("--save-checkpoint-dir", type=Path, default=None)
        if suite_name == "text":
            ps.add_argument("--corpus-path", type=Path, default=None)
            ps.add_argument("--anchor-npz-path", type=Path, default=None)
            ps.add_argument(
                "--hf-anchors",
                type=str,
                choices=("split_a", "split_b"),
                default=None,
                help="Auto-download pinned frozen TS anchors from HF for cross-modal R@10 evaluation",
            )
            ps.add_argument("--save-checkpoint-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    presets = _load_presets()

    if args.command == "smoke":
        from benchmarks.text.train_and_eval import run_text_benchmark
        from benchmarks.vision.train_and_eval import run_vision_benchmark

        summary = {
            "vision": run_vision_benchmark(loss_name="shared_gaussianization", smoke=True),
            "text": run_text_benchmark(loss_name="mmse_lw", smoke=True),
        }
        if args.output_dir is not None:
            save_run_result(args.output_dir / "smoke_summary.json", summary)
        print("Tier-0 CPU smoke PASSED across vision and text!")
        return 0

    suite = args.command
    suite_presets = presets.get(suite, {})
    if args.preset not in suite_presets:
        valid = ", ".join(sorted(suite_presets))
        raise SystemExit(f"Unknown {suite} preset={args.preset!r}. Available: {valid}")

    preset = suite_presets[args.preset]
    runs = list(preset["runs"])
    if args.arm is not None:
        runs = [r for r in runs if r["name"] == args.arm]
        if not runs:
            raise SystemExit(f"Arm {args.arm!r} not found in preset {args.preset!r}")

    if suite == "timeseries":
        if (args.source == "synthetic") != (args.windows is None):
            parser.error("Supply --windows exactly for local or mixed training")
        if args.resume and args.save_checkpoint_dir is None:
            parser.error("--resume requires --save-checkpoint-dir")
        if args.resume and not any(
            (args.save_checkpoint_dir / run["name"] / "training.pt").is_file() for run in runs
        ):
            parser.error("No checkpoints found for the selected runs")
        for run in runs:
            run["kwargs"].update(source=args.source, steps=2 if args.smoke else args.steps,
                                 seconds=args.seconds, seed=args.seed if args.seed is not None else 42)
    if args.dry_run:
        _print_dry_run(suite, args.preset, {**preset, "runs": runs})
        return 0

    outputs: list[dict[str, Any]] = []
    for run_spec in runs:
        kwargs = dict(run_spec.get("kwargs", {}))
        if args.seed is not None:
            kwargs["seed"] = args.seed
        kwargs["smoke"] = bool(args.smoke)
        if suite == "timeseries":
            from benchmarks.timeseries import run_timeseries_benchmark

            directory = args.save_checkpoint_dir
            arm_dir = directory / run_spec["name"] if directory else None
            resume = args.resume and (len(runs) == 1 or (arm_dir / "training.pt").is_file())
            res = run_timeseries_benchmark(
                **kwargs, windows=args.windows, resume=resume, save_checkpoint_dir=arm_dir,
            )
            outputs.append({**res, "arm_name": run_spec["name"]})
            if args.output is not None:
                save_run_result(args.output, {"suite": suite, "preset": args.preset, "results": outputs})
            continue
        kwargs["activation_checkpointing"] = bool(args.activation_checkpointing)
        kwargs["grad_accum_steps"] = int(args.grad_accum_steps)
        kwargs["allow_grad_accum_mismatch"] = bool(args.allow_grad_accum_mismatch)

        if suite == "vision":
            from benchmarks.vision.train_and_eval import run_vision_benchmark

            kwargs["cache_dir"] = args.cache_dir
            kwargs["offline"] = bool(args.offline)
            if args.replay_checkpoint_dir is not None:
                kwargs["replay_checkpoint_dir"] = args.replay_checkpoint_dir
            elif args.hf_checkpoint is not None:
                kwargs["replay_checkpoint_dir"] = _resolve_hf_vision_checkpoint(
                    args.hf_checkpoint, cache_dir=args.cache_dir, offline=bool(args.offline)
                )
            if args.save_checkpoint_dir is not None:
                kwargs["save_checkpoint_dir"] = (
                    args.save_checkpoint_dir
                    if len(runs) == 1
                    else args.save_checkpoint_dir / run_spec["name"]
                )
            res = run_vision_benchmark(**kwargs)
        elif suite == "text":
            from benchmarks.text.train_and_eval import run_text_benchmark

            if args.corpus_path is not None:
                kwargs["corpus_path"] = args.corpus_path
            elif not args.smoke:
                kwargs["corpus_path"] = _resolve_hf_text_corpus(
                    cache_dir=args.cache_dir, offline=bool(args.offline)
                )
            if args.anchor_npz_path is not None:
                kwargs["anchor_npz_path"] = args.anchor_npz_path
            elif args.hf_anchors is not None:
                kwargs["anchor_npz_path"] = _resolve_hf_text_anchors(
                    args.hf_anchors, cache_dir=args.cache_dir, offline=bool(args.offline)
                )
            if args.save_checkpoint_dir is not None:
                kwargs["save_checkpoint_dir"] = (
                    args.save_checkpoint_dir
                    if len(runs) == 1
                    else args.save_checkpoint_dir / run_spec["name"]
                )
            res = run_text_benchmark(**kwargs)
        else:
            raise AssertionError(f"Unhandled suite: {suite}")

        res["arm_name"] = run_spec["name"]
        outputs.append(res)

    payload = {"suite": suite, "preset": args.preset, "results": outputs}
    if args.output is not None:
        save_run_result(args.output, payload)
    if suite == "timeseries" and args.output is None:
        print(json.dumps(payload, indent=2))
        return 0
    print(json.dumps({"suite": suite, "preset": args.preset, "completed_arms": [o["arm_name"] for o in outputs]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
