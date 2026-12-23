"""Stage B. Matched raw-CLS training heads on Dataset v2 training paraphrases only."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import transformers
from torch import nn

from .dataset_v2 import digest
from .projectors import CFG, TRAIN, Study, log

# Hidden widths, normalization, activation. Every readout has bias and width 256.
_HEADS = {
    "raw_linear": ((), None, False),
    "raw_affine2": ((2048,), None, False),
    "raw_gelu": ((2048,), None, True),
    "raw_ln": ((2048,), nn.LayerNorm, False),
    "raw_bn": ((2048,), nn.BatchNorm1d, False),
    "raw_ln_gelu": ((2048,), nn.LayerNorm, True),
    "raw_bn_gelu": ((2048,), nn.BatchNorm1d, True),
    "raw_affine3": ((2048, 2048), None, False),
    "raw_ln_gelu_512": ((512,), nn.LayerNorm, True),
}
ARMS: list[str] = list(_HEADS)


def make_head(arm: str, d: int, seed: int) -> nn.Module:
    """Construct the CPU head without perturbing encoder or caller RNG streams."""
    widths, norm, gelu = _HEADS[arm]
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        layers: list[nn.Module] = []
        for width in widths:
            layers.append(nn.Linear(d, width, bias=False))
            if norm:
                layers.append(norm(width))
            if gelu:
                layers.append(nn.GELU())
            d = width
        return nn.Sequential(*layers, nn.Linear(d, 256))


class GradientStudy(Study):
    """One seed per writer. All arms share the analytical study's replay loop."""

    def __init__(self, root: Path, out: Path, smoke: bool, seed: int):
        super().__init__(
            root,
            out,
            smoke,
            "cpu" if smoke else "cuda",
            identity_file=f"identity-{seed}.json",
            extra_tag=dict(
                stage="gradient_train",
                source=digest(Path(__file__)),
                loop=digest(Path(__file__).with_name("projectors.py")),
                numpy=np.__version__,
                transformers=str(transformers.__version__),
                training_sha256=CFG["dataset"]["training_sha256"],
            ),
        )
        self.seed = seed
        self.early = 1 if smoke else 32

    def training_head(self, arm: str, seed: int) -> nn.Module:
        return make_head(arm, self.d, seed).to(self.device)

    def training_config(self, head: nn.Module) -> dict:
        return dict(
            TRAIN,
            arms=ARMS,
            steps=self.steps,
            batch_size=self.batch,
            warmup_steps=1 if self.smoke else TRAIN["warmup_steps"],
            conventions="Raw CLS, bias-free hidden linears, biased output, joint 8 x B BatchNorm.",
            head_parameters=sum(p.numel() for p in head.parameters()),
            head_architecture=str(head),
        )

    def run_phase(self, phase: str) -> None:
        if phase not in ("early", "full"):
            raise ValueError("Unknown phase")
        if phase == "full":
            for arm in ARMS:
                run = self.out / "runs" / f"{self.seed}-{arm}"
                if not (run / "run.json").exists() and not (
                    (run / "partial.json").exists() and (run / "resume.pt").exists()
                ):
                    raise RuntimeError(f"Missing early phase or resume state for {run}")
        self.training_data()
        for arm in ARMS:
            result = self.train(
                arm, self.seed, stop_at=self.early if phase == "early" else None
            )
            log(
                "phase_complete",
                arm=arm,
                seed=self.seed,
                step=result["intermediate_checkpoints"][-1]["step"],
                head_parameters=result["resolved_config"]["head_parameters"],
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-v2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=TRAIN["seeds"])
    parser.add_argument("--phase", required=True, choices=("early", "full"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not os.environ.get("STUDY_COMMIT"):
        raise ValueError("Pin STUDY_COMMIT before running")
    torch.set_float32_matmul_precision("highest")
    study = GradientStudy(args.dataset_v2, args.output, args.smoke, args.seed)
    log("starting", seed=args.seed, phase=args.phase, smoke=args.smoke)
    study.run_phase(args.phase)
    log("complete", seed=args.seed, phase=args.phase)


if __name__ == "__main__":
    main()
