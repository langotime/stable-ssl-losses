"""Resumable Dataset v2 matrix runner. The training stream contains no signal data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.common.runtime import seed_everything
from losses import SphericalLogSIGRegLoss, build_loss
from losses._common import spherical_positive_coherence

from .dataset_v2 import MANIFEST_SHA256, digest, load_dataset
from .model import (
    FullWristbandRefLoss,
    HistoricalHalfRangeSIGRegLoss,
    TextModelConfig,
    build_text_encoder,
    save_text_encoder_safetensors,
)
from .train_and_eval import _sample_cropped_token_views

BERT = "86b5e0934494bd15c9632b12f734a8a67f723594"
MATRIX = Path(__file__).parents[1] / "configs/text_v2.json"


class LegacyEP(SphericalLogSIGRegLoss):
    """Historical Epps–Pulley controls on raw Euclidean projections."""

    def __init__(self, *, b_ref: float | None = None, lamb: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.b_ref, self.lamb = b_ref, lamb

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        z = views.float()
        ep = torch.stack([self._ep_unbiased_single(v)[0] for v in z])
        if self.b_ref is not None:
            mse = (z - z[: self.n_global].mean(0)).square().mean()
            return (1 - self.lamb) * mse + self.lamb * self.b_ref * ep.mean()
        inv, _ = spherical_positive_coherence(
            F.normalize(z, dim=-1, eps=1e-6), n_global=self.n_global
        )
        return -inv.log() + self.p * (ep + self.log_eps).log().mean()


def objective(c: dict) -> torch.nn.Module:
    name = c["loss_name"]
    kw = c["loss_kwargs"]
    cls = {
        "full_wristband_ref": FullWristbandRefLoss,
        "historical_sigreg_half_range": HistoricalHalfRangeSIGRegLoss,
        "fixed_scale_sigreg": LegacyEP,
        "euclidean_log_sigreg": LegacyEP,
    }.get(name)
    return cls(**kw) if cls else build_loss(name, **kw)


def indices(c: dict, step: int, n: int = 20000) -> np.ndarray:
    """A counter-based two-step schedule. Paired modes differ only by partner placement."""
    b = c["batch_size"]
    family = c.get("corpus_family", "base-20k")
    m = 0 if family == "base-20k" else b // (2 if "50pct" in family else 4)
    seed = c["seed"]
    rng = np.random.default_rng([seed, step, 0])
    base = rng.choice(n, b - m, replace=False)
    if not m:
        return base
    pair_rng = np.random.default_rng([seed, step // 2, 1])
    side = step % 2
    if "samebatch" in family or "adjacent" in family:
        pairs = pair_rng.choice(4800, m, replace=False)
        first = pair_rng.integers(0, 2, m)
        both = np.stack([2 * pairs + first, 2 * pairs + 1 - first], axis=1)
        add = both[:, side] if "adjacent" in family else both.reshape(2, m)[side]
    else:
        add = pair_rng.choice(9600, 2 * m, replace=False).reshape(2, m)[side]
    return np.concatenate([base, n + add])


def pool(c: dict) -> str:
    f = c.get("corpus_family", "base-20k")
    if f == "base-20k":
        return ""
    if f.startswith("seen-"):
        return "seen"
    if "generic" in f:
        return "generic"
    if "singletons" in f:
        return "single"
    return "twins"


def batch(c: dict, step: int, tokens: list, tok, device: str) -> tuple:
    full = "corpus_family" in c or c["loss_name"] == "mlm_only"
    if "corpus_family" in c:
        # Draws and mask choices travel with the secondary example across placements.
        samples = []
        for i in indices(c, step):
            time_index = step if i < 20000 else step // 2
            rng = np.random.default_rng([c["seed"], time_index, 2, int(i)])
            rows = tokens[i]
            cols = []
            for j in rng.permutation(len(rows))[:2]:
                v = np.asarray(rows[j], dtype=np.int64)
                cols.append(
                    [
                        tok.cls_token_id,
                        *np.where(
                            rng.random(len(v)) < c["mask_ratio"], tok.mask_token_id, v
                        ).tolist(),
                        tok.sep_token_id,
                    ]
                )
            samples.append(cols)
        seq = [a for group in zip(*samples, strict=True) for a in group]
        data = np.zeros((len(seq), max(map(len, seq))), dtype=np.int64)
        for j, v in enumerate(seq):
            data[j, : len(v)] = v
        x = torch.from_numpy(data).to(device)
        return x, x.ne(0).long()
    x, m = _sample_cropped_token_views(
        tokens,
        indices(c, step),
        n_views=c["n_views"],
        n_global=max(1, c["n_global_views"]),
        gscale=(1.0, 1.0) if full else (0.5, 1.0),
        lscale=(0.15, 0.5),
        mask_ratio=0 if c["loss_name"] == "mlm_only" else c["mask_ratio"],
        cls_id=tok.cls_token_id,
        sep_id=tok.sep_token_id,
        mask_id=tok.mask_token_id,
        pad_id=tok.pad_token_id,
        max_length=128,
        rng=np.random.default_rng([c["seed"], step, 2]),
    )
    return x.to(device), m.to(device)


def mlm_loss(model, head, x, m, tok):
    eligible = (
        (x > 0)
        & (x != tok.cls_token_id)
        & (x != tok.sep_token_id)
        & (x != tok.unk_token_id)
        & (x != tok.mask_token_id)
    )
    selected = eligible & (torch.rand_like(x, dtype=torch.float) < 0.15)
    target = x[selected]
    u = torch.rand_like(x, dtype=torch.float)
    corrupted = x.masked_fill(selected & (u < 0.8), tok.mask_token_id)
    replace = selected & (u >= 0.8) & (u < 0.9)
    corrupted = torch.where(
        replace,
        torch.randint(104, model.cfg.vocab_size, x.shape, device=x.device),
        corrupted,
    )
    h = model.backbone(input_ids=corrupted, attention_mask=m).last_hidden_state
    return F.cross_entropy(head(h[selected]).float(), target)


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def snapshot(model, path: Path, signature: str, step: int) -> dict:
    stage = path.with_name(path.name + "-staging")
    save_text_encoder_safetensors(
        model, stage, metadata=dict(signature=signature, steps=step)
    )
    path.mkdir(exist_ok=True, parents=True)
    record = {}
    for name in ("model.safetensors", "config.json"):
        item = stage / name
        record[name] = digest(item)
        item.replace(path / name)
    return record


def snapshot_steps(steps: int) -> set[int]:
    return {
        0,
        steps,
        *[int(steps * x) for x in (0.025, 0.0625, 0.125, 0.25, 0.50, 0.75)],
    }


def train(
    c: dict,
    model,
    head,
    tokens: list,
    tok,
    out: Path,
    signature: str,
    *,
    stop: int | None = None,
) -> dict:
    """Interrupted and uninterrupted runs use the same step-indexed sampler and mask stream."""
    device = next(model.parameters()).device
    opt = c["optimizer"]
    network = torch.nn.ModuleList([model] + ([head] if head is not None else []))
    aux = head if head is not None else model.projector
    seen = {id(p) for p in model.backbone.parameters()}
    sets = [
        {"params": model.backbone.parameters()},
        {"params": [p for p in aux.parameters() if id(p) not in seen]},
    ]
    optimizer = torch.optim.AdamW(sets, lr=opt["lr"], weight_decay=opt["weight_decay"])
    loss_fn = None if head is not None else objective(c).to(device)
    steps = c["steps"]
    milestones = snapshot_steps(steps)
    state = out / "resume.pt"
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(signature=signature, step=0, clips=0, seconds=0.0, trajectory={})
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        stats = saved["stats"]
        if stats["signature"] != signature or not 0 <= stats["step"] <= steps:
            raise ValueError("Resume mismatch")
        network.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        ns = saved["numpy"]
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), *ns[2:]))
        torch.set_rng_state(saved["rng"])
        random.setstate(saved["python"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda"])
        del saved
    else:
        stats["trajectory"]["0"] = snapshot(model, out / "step-0", signature, 0)
    network.train()
    start = time.monotonic()
    for i in range(stats["step"], steps):
        warm = max(1, int(opt["warmup_frac"] * steps))
        floor = 0.05 if c["schedule"] == "cosine_floor" else 0.0
        phase = (i + int(bool(floor)) - warm) / max(steps - warm, 1)
        scale = (
            (i + 1) / warm
            if i < warm
            else floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * phase))
        )
        for group, key in zip(
            optimizer.param_groups, ("backbone_lr", "lr"), strict=True
        ):
            group["lr"] = opt[key] * scale
        x, m = batch(c, i, tokens, tok, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            if head is not None:
                loss = mlm_loss(model, head, x, m, tok)
            else:
                _, z = model(x, m)
        if head is None:
            loss = loss_fn(z.reshape(c["n_views"], c["batch_size"], -1))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            network.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        step = i + 1
        stats.update(
            step=step, loss=float(loss.detach()), clips=stats["clips"] + int(grad > 1)
        )
        if not math.isfinite(stats["loss"]):
            raise ValueError("Nonfinite training loss")
        if step in milestones:
            stats["trajectory"][str(step)] = snapshot(
                model, out / f"step-{step}", signature, step
            )
        if step % min(1000, max(1, steps // 2)) == 0 or step == stop or step == steps:
            stats["seconds"] += time.monotonic() - start
            checkpoint(
                state,
                dict(
                    stats=stats,
                    model=network.state_dict(),
                    optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state(),
                    numpy=(
                        np.random.get_state()[0],
                        np.random.get_state()[1].tolist(),
                        *np.random.get_state()[2:],
                    ),
                    python=random.getstate(),
                    cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                ),
            )
            print(out.name, step, stats["loss"], stats["seconds"], flush=True)
            start = time.monotonic()
            if step == stop:
                return stats
    return stats


def tokenize(tok, rows: list) -> list:
    flat = [t for row in rows for t in row["views"]]
    result = tok(flat, add_special_tokens=False, return_attention_mask=False)[
        "input_ids"
    ]
    if max(map(len, result)) > 126:
        raise ValueError("Truncation")
    it = iter(result)
    return [[next(it) for _ in r["views"]] for r in rows]


@torch.no_grad()
def export(model, eval_tokens: dict, path: Path, device: str) -> None:
    """Keep each gallery separate. Layer numbers count blocks from one."""
    from safetensors.torch import save_file

    model.eval()
    bank = {}
    for split, groups in eval_tokens.items():
        for view in range(3):
            items = [row[view] for row in groups]
            buffers = {}
            for j in range(0, len(items), 128):
                x = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor([101, *row, 102]) for row in items[j : j + 128]],
                    batch_first=True,
                ).to(device)
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    depth = model.depth
                    ids = sorted({depth // 3 - 1, 2 * depth // 3 - 1, depth - 1})
                    reps = model.extract_layers(
                        x, x.ne(0).long(), layer_indices=tuple(ids)
                    )
                    names = [f"layer{i + 1}" for i in ids]
                    if model.projector is not None:
                        reps.append(model.projector(reps[-1]))
                        names.append("projection")
                for name, value in zip(names, reps, strict=True):
                    buffers.setdefault(f"{split}.{view}.{name}", []).append(
                        value.detach().float().cpu()
                    )
            for name, parts in buffers.items():
                value = torch.cat(parts)
                if len(value) != len(items) or not torch.isfinite(value).all():
                    raise ValueError(name)
                bank[name] = value.contiguous()
    tmp = path.with_suffix(".partial")
    save_file(bank, str(tmp))
    tmp.replace(path)


def setup(c: dict, device: str) -> tuple:
    seed_everything(c["seed"])
    mlm = c["loss_name"] == "mlm_only"
    cfg = TextModelConfig(
        mode=c["model_mode"],
        proj_norm=c["proj_norm"],
        proj_out_dim=c["proj_out_dim"],
        init_revision=BERT,
        local_files_only=True,
        has_projector=not mlm,
        activation_checkpointing=c["batch_size"] >= 512,
    )
    model = build_text_encoder(cfg, load_pretrained_weights=not mlm)
    head = None
    if mlm:
        from transformers import BertForMaskedLM

        pretrained = BertForMaskedLM.from_pretrained(
            cfg.init_from, revision=BERT, local_files_only=True
        )
        pretrained.to(device)
        pretrained.tie_weights()
        if (
            pretrained.cls.predictions.decoder.weight
            is not pretrained.bert.embeddings.word_embeddings.weight
        ):
            raise ValueError("Untied MLM")
        model.backbone = pretrained.bert
        head = pretrained.cls.to(device)
    return model.to(device), head


def verify(out: Path, signature: str) -> bool:
    if not (out / "done.json").exists():
        return False
    doc = json.loads((out / "done.json").read_text())
    if doc["signature"] != signature:
        raise ValueError("Run fingerprint mismatch")
    if digest(out / "core.safetensors") != doc["bank"]:
        raise ValueError("Bank mismatch")
    target = 0 if doc["control"] else doc["config"]["steps"]
    if doc["step"] != target or set(map(int, doc["trajectory"])) != snapshot_steps(
        target
    ):
        raise ValueError("Incomplete trajectory")
    for step, files in doc["trajectory"].items():
        if set(files) != {"model.safetensors", "config.json"}:
            raise ValueError("Missing checkpoint file")
        for name, expected in files.items():
            if digest(out / f"step-{step}" / name) != expected:
                raise ValueError(name)
    return True


def run(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not args.cpu:
        raise RuntimeError("GPU required")
    matrix = json.loads(MATRIX.read_text())
    tok = AutoTokenizer.from_pretrained(
        "google-bert/bert-base-uncased", revision=BERT, local_files_only=True
    )
    rows, _ = load_dataset(args.dataset)
    base = tokenize(tok, rows["ssl"])
    evaluation = {k: tokenize(tok, rows[k]) for k in ("fit", "val", "test")}
    extra = {}
    if args.supplement:
        if digest(args.supplement) != args.supplement_sha:
            raise ValueError("Extension checksum")
        lines = [json.loads(r) for r in args.supplement.read_text().splitlines()]
        for key in ("seen", "twins", "single", "generic"):
            selected = [r for r in lines if r["pool"] == key]
            if len(selected) != 9600:
                raise ValueError(key)
            if key in ("seen", "twins"):
                for a, b in zip(selected[::2], selected[1::2], strict=True):
                    if a["pair"] != b["pair"] or a["member"] == b["member"]:
                        raise ValueError("Pair order")
            extra[key] = tokenize(tok, selected)
    for name in args.runs:
        c = matrix[name]
        key = pool(c)
        tokens = base + extra[key] if key else base
        identity = [
            args.revision,
            args.control,
            MANIFEST_SHA256,
            BERT,
            c,
            torch.__version__,
            args.supplement_sha if key else None,
        ]
        signature = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()
        out = args.output / name
        if verify(out, signature):
            (out / "resume.pt").unlink(missing_ok=True)
            continue
        print("start", name, signature, flush=True)
        model, head = setup(c, device)
        if args.control:
            out.mkdir(parents=True, exist_ok=True)
            if args.control == "random":
                seed_everything(c["seed"])
                model = build_text_encoder(model.cfg, load_pretrained_weights=False).to(
                    device
                )
            stats = dict(
                signature=signature,
                step=0,
                trajectory={"0": snapshot(model, out / "step-0", signature, 0)},
            )
        else:
            stats = train(c, model, head, tokens, tok, out, signature)
        export(model, evaluation, out / "core.safetensors", device)
        stats.update(
            bank=digest(out / "core.safetensors"),
            name=name,
            config=c,
            identity=identity,
            control=args.control,
        )
        atomic_json(out / "done.json", stats)
        verify(out, signature)
        (out / "resume.pt").unlink(missing_ok=True)
        print("complete", name, flush=True)
        del model, head


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--supplement", type=Path)
    p.add_argument("--supplement-sha")
    p.add_argument("--revision", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--control", choices=["initial", "random"])
    p.add_argument("runs", nargs="+")
    run(p.parse_args())
