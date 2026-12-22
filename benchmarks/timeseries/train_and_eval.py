"""[Adapted] Hands-on loss comparison with the native LeJEPA and LeNEPA models."""

from __future__ import annotations

import hashlib
import inspect
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from benchmarks.timeseries.data import TrainingWindows, synthetic


@torch.no_grad()
def diagnostics(
    model: nn.Module, recipe: str, device: str, smoke: bool
) -> dict[str, Any]:
    """Same independent probe fit/test processes across checkpoints, seeds and data sources."""
    model.eval()
    n = 64 if smoke else 1024
    x, y = synthetic(np.random.default_rng([8517, 2]), n, model.config.channel_size)

    def score(features: np.ndarray) -> float:
        mid = n // 2
        probe = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
        probe.fit(features[:mid], y[:mid])
        return float(probe.score(features[mid:], y[mid:]))

    features: dict[int, list[torch.Tensor]] = {}
    temporal = []
    for batch in torch.from_numpy(x[:, None]).split(64):
        batch = batch.to(device)
        layers, _ = (
            model.encoder(batch)
            if recipe == "lenepa"
            else model.encoder.forward_vit_layers(batch)
        )
        for i in range(layers.depth + 1):
            tokens = layers.patch_tokens(i).float()
            features.setdefault(i, []).append(tokens.mean(1).cpu())
        temporal.append(tokens.std(dim=1).mean().item())
    arrays = {i: torch.cat(v).numpy() for i, v in features.items()}
    last = arrays[model.config.depth]
    return {
        "probe_fit_n": n // 2,
        "probe_test_n": n // 2,
        "accuracy_by_layer": {str(i): score(a) for i, a in arrays.items()},
        "fft_accuracy": score(np.abs(np.fft.rfft(x))),
        "raw_accuracy": score(x),
        "temporal_std": float(np.mean(temporal)),
        "centered_last": compute_rankme_and_pr(last - last.mean(0)),
    }


def run_timeseries_benchmark(
    *,
    recipe: str,
    loss_name: str,
    source: str = "synthetic",
    windows: Path | None = None,
    steps: int = 5000,
    batch_size: int = 256,
    seed: int = 42,
    smoke: bool = False,
    seconds: float = 3000,
    save_checkpoint_dir: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one arm. The timer covers training, excluding setup and diagnostics."""
    try:
        from models.stable_ssl import build_model
    except ImportError as exc:
        raise ImportError(
            "Set PYTHONPATH to the LeNEPA integration checkout. See benchmarks/timeseries/README.md"
        ) from exc
    if steps < 1 or seconds <= 0 or not np.isfinite(seconds) or not 0 <= seed < 2**32:
        raise ValueError("Invalid steps, seconds or seed")
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() and not smoke else "cpu"
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if smoke:
        steps, batch_size = 2, 8
    size = (
        dict(length=64, dim=32, depth=2, num_slices=16)
        if smoke
        else dict(length=512, dim=256, depth=8, num_slices=256)
    )
    data = TrainingWindows(source, windows, size["length"], batch_size, seed)
    spec = dict(
        recipe=recipe, loss_name=loss_name, batch_size=batch_size, steps=steps, **size
    )
    config = dict(
        **spec,
        source=source,
        windows_sha256=data.sha256,
        seed=seed,
        smoke=smoke,
        device=device,
        bf16=bf16,
    )
    model = build_model(**spec).to(device)
    cfg = model.config
    config["model_config"] = asdict(cfg)
    # Bind resume to both source trees, including imported helpers.
    from configs.pretrain import Config

    import losses

    for key, obj in [
        ("models", build_model),
        ("losses", losses),
        ("config", Config),
        ("training", TrainingWindows),
    ]:
        root = Path(inspect.getfile(obj)).parent
        digest = hashlib.sha256()
        for source_file in sorted(root.rglob("*.py")):
            digest.update(str(source_file.relative_to(root)).encode())
            digest.update(hashlib.sha256(source_file.read_bytes()).digest())
        config[key + "_sha256"] = digest.hexdigest()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        betas=cfg.opt_betas,
        eps=cfg.opt_eps,
        weight_decay=cfg.weight_decay,
    )
    path = save_checkpoint_dir / "training.pt" if save_checkpoint_dir else None
    before = diagnostics(model, recipe, device, smoke)
    completed, elapsed, loss_value = 0, 0.0, None
    if resume:
        if path is None:
            raise ValueError("Resume requires --save-checkpoint-dir")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Checkpoint configuration or dataset mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed, elapsed, loss_value = state["step"], state["elapsed"], state["loss"]
        torch.set_rng_state(state["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif path and path.exists():
        raise FileExistsError(f"Use --resume or a new directory: {path}")

    def save() -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                config=config,
                step=completed,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                elapsed=elapsed,
                loss=loss_value,
            ),
            tmp,
        )
        os.replace(tmp, path)

    model.train()
    start, prior = time.monotonic(), elapsed
    while completed < steps and elapsed < seconds:
        # Native block masks use NumPy's legacy RNG, independent of the loss sketch.
        np.random.seed([seed, completed, 3])
        batch = data.batch_at(completed).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            loss = model(batch)["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {completed}")
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), cfg.gradient_clip, error_if_nonfinite=True
        )
        optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        completed += 1
        loss_value = loss.item()
        elapsed = prior + time.monotonic() - start
        if completed % cfg.checkpoint_interval == 0:
            save()
            elapsed = prior + time.monotonic() - start
    save()
    return dict(
        config=config,
        completed_steps=completed,
        truncated=completed < steps,
        training_seconds=elapsed,
        budget_seconds=seconds,
        last_loss=loss_value,
        baseline_step0=before,
        synthetic_probe=diagnostics(model, recipe, device, smoke),
    )
