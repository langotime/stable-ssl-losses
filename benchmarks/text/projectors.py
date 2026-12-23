"""Text-only analytical head study. See benchmarks/configs/text-analytical-projectors.yaml."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoTokenizer, BertConfig, BertModel

from losses import build_loss

from . import paired_v2
from .dataset_v2 import digest, load_dataset
from .projector_math import (
    derange,
    haar,
    pick,
    policy,
    reconstruction,
    scores,
    stability_pair,
    synthetic,
    whiten,
)
from .train_and_eval import _sample_cropped_token_views

SPEC = Path(__file__).resolve().parents[1] / "configs/text-analytical-projectors.yaml"
CFG = yaml.safe_load(SPEC.read_text())
TRAIN = CFG["experiments"]["training_transfer"]["training"]
ARMS = TRAIN["arms"]
PILOTS = ARMS + ["mlp_narrow", "mlp_shallow", "mlp_bn"]


def atomic(path: Path, save) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    save(tmp)
    with tmp.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def record(path: Path, obj: dict) -> None:
    atomic(
        path, lambda f: f.write_text(json.dumps(obj, allow_nan=False, sort_keys=True))
    )


def save(path: Path, obj: dict) -> None:
    atomic(path, lambda f: torch.save(obj, f))


def read(path: Path, device="cpu") -> dict:
    return torch.load(path, weights_only=True, map_location=device)


def log(event: str, **kw) -> None:
    print(
        json.dumps(dict(event=event, time=time.time(), **kw), allow_nan=False),
        flush=True,
    )


def chunks(ids, n):
    for start in range(0, len(ids), n):
        yield ids[start : start + n]


def risk(x: Tensor, neg, positive=None) -> Tensor:
    a, b = x.unbind(1)
    target = b if positive is None else b[positive]
    return F.softplus(F.cosine_similarity(a, b[neg]) - F.cosine_similarity(a, target))


def norm(gs) -> Tensor:
    return sum(v.square().sum() for v in gs).sqrt()


class CLS(nn.Module):
    def __init__(self, bert):
        super().__init__()
        self.model = bert

    def forward(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]


class Study:
    def __init__(
        self,
        root: Path,
        out: Path,
        smoke: bool,
        device: str,
        *,
        identity_file: str = "identity.json",
        extra_tag: dict | None = None,
    ):
        self.root, self.out, self.smoke, self.device = root, out, smoke, device
        self.ds = CFG["dataset"]
        self.model_id = CFG["models"]["text_encoder"]
        self.rev = CFG["models"]["encoder_tokenizer_revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.rev, local_files_only=True
        )
        self.micro = 4 if smoke else 32
        self.batch = 4 if smoke else TRAIN["batch_size"]
        self.steps = 2 if smoke else TRAIN["steps"]
        self.draws = 2 if smoke else 16
        self.seed_list = [74] if smoke else TRAIN["seeds"]
        self.folds = {}
        self.d = 16 if smoke else 768
        sizes = self.ds["diagnostic_allocation"]
        ids = np.random.default_rng(74).permutation(self.ds["counts"]["ssl"])
        if smoke:
            sizes = dict(zip(sizes, [32, 16, 16, 8, 8, 16], strict=True))
        blocks = np.split(
            ids[: sum(sizes.values())], np.cumsum(list(sizes.values()))[:-1]
        )
        self.folds = dict(zip(sizes, blocks, strict=True))
        self.all_ids = np.concatenate(blocks)
        fingerprint = dict(
            spec=digest(SPEC),
            release=self.ds["manifest_sha256"],
            smoke=smoke,
            code=os.environ.get("STUDY_COMMIT", digest(Path(__file__))),
            allocation=hashlib.sha256(self.all_ids.tobytes()).hexdigest(),
            torch=str(torch.__version__),
        )
        fingerprint.update(extra_tag or {})
        self.tag = fingerprint
        tag = out / identity_file
        if tag.exists() and json.loads(tag.read_text()) != fingerprint:
            raise RuntimeError("Run directory belongs to a different configuration")
        record(tag, fingerprint)

    def training_data(self):
        path = self.root / self.ds["training_file"]
        if digest(path) != self.ds["training_sha256"]:
            raise ValueError("Unexpected training corpus")
        with path.open() as f:
            rows = [json.loads(line) for line in f]
        assert all(
            r["id"] == i and r["split_role"] == "train_views"
            for i, r in enumerate(rows)
        )
        self.text = [r["views"] for r in rows]
        self.tokens = [None] * len(rows)
        for block in chunks(self.all_ids, 512):
            ids = self.tokenizer(
                [v for i in block for v in self.text[i]],
                add_special_tokens=False,
                truncation=True,
                max_length=126,
            )["input_ids"]
            for j, i in enumerate(block):
                self.tokens[i] = ids[6 * j : 6 * j + 6]

    def model(self, *, random=False, double=False):
        torch.manual_seed(74)
        if self.smoke:
            cfg = BertConfig(
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
                vocab_size=30522,
            )
            bert = BertModel(cfg, add_pooling_layer=False)
        elif random:
            bert = BertModel(BertConfig(), add_pooling_layer=False)
        else:
            bert = BertModel.from_pretrained(
                self.model_id,
                add_pooling_layer=False,
                local_files_only=True,
                revision=self.rev,
            )
        if double:
            bert.set_attn_implementation("eager")
        return (
            CLS(bert)
            .to(device=self.device, dtype=torch.float64 if double else torch.float32)
            .eval()
        )

    def inputs(self, texts):
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        return batch.input_ids.to(self.device), batch.attention_mask.to(self.device)

    def clean(self, ids):
        return self.inputs([v for i in ids for v in self.text[i][:2]])

    @torch.no_grad()
    def paired(self, model, ids, updates=None):
        vals = []
        for block in chunks(ids, self.micro):
            args = self.clean(block)
            val = (
                model(*args)
                if updates is None
                else torch.func.functional_call(model, updates, args)
            )
            vals.append(val.reshape(len(block), 2, -1))
        return torch.cat(vals)

    def gradient(self, model, ids, *, seed=74, shuffle=False, proj=None):
        """Microbatch the exact finite objective, including cross-batch negative partners."""
        model.zero_grad(set_to_none=True)
        neg = derange(len(ids), seed)
        pos = derange(len(ids), seed + 1000) if shuffle else np.arange(len(ids))
        for part in chunks(np.arange(len(ids)), self.micro):
            if proj is None:
                texts = [
                    v
                    for i in part
                    for v in (
                        self.text[ids[i]][0],
                        self.text[ids[pos[i]]][1],
                        self.text[ids[neg[i]]][1],
                    )
                ]
                a, b, c = model(*self.inputs(texts)).reshape(len(part), 3, -1).unbind(1)
                loss = F.softplus(
                    F.cosine_similarity(a, c) - F.cosine_similarity(a, b)
                ).sum()
            else:
                a, b = model(*self.clean(ids[part])).reshape(len(part), 2, -1).unbind(1)
                loss = ((a - b) @ proj).square().sum() / 2
            (loss / len(ids)).backward()
        grad = {
            k: p.grad.detach() if p.grad is not None else torch.zeros_like(p)
            for k, p in model.named_parameters()
        }
        model.zero_grad(set_to_none=True)
        return grad

    def score(self, model, ids, direction, white):
        """Exact JVP via reverse-over-reverse on the difference, with frozen coordinates."""
        params = dict(model.named_parameters())
        score = 0
        for block in chunks(ids, min(16, self.micro)):
            inputs = self.clean(block)

            def delta(*p, inputs=inputs):
                x = torch.func.functional_call(
                    model, dict(zip(params, p, strict=True)), inputs
                )
                a, b = x.reshape(-1, 2, x.size(1)).unbind(1)
                return (a - b) @ white

            v, dv = torch.autograd.functional.jvp(
                delta, tuple(params.values()), tuple(direction.values())
            )
            score = score + dv.T @ v
        return (score + score.T) / len(ids)

    def select(self, model):
        path = self.out / "selector.pt"
        if path.exists():
            return read(path, self.device)
        a, b, c = (
            self.folds[k] for k in ("coordinate_fit", "selector_fit", "risk_fit")
        )
        coords = self.paired(model, a)
        mu, z, ev = whiten(coords)
        x = (self.paired(model, b) - mu) @ z
        s, emp, cross = scores(x)
        r = self.gradient(model, c)
        g = self.score(model, b, r, z)
        w = policy(g)
        grad = self.gradient(model, b, proj=z @ w)
        exact = sum((grad[k] * r[k]).sum() for k in grad)
        estimate = (w.T @ g @ w).trace() / 2
        torch.testing.assert_close(exact, estimate, rtol=2e-5, atol=1e-7)
        finite = []
        h = (
            1e-5
            * norm(p.detach() for p in model.parameters())
            / norm(grad.values()).clamp_min(1e-20)
        )
        for eta in (h, h / 2):
            vals = []
            for sign in [-1, 1]:
                moved = {
                    k: p.detach() + sign * eta * grad[k]
                    for k, p in model.named_parameters()
                }
                vals.append(
                    risk(self.paired(model, c, moved), derange(len(c), 74)).mean()
                )
            finite.append(float((vals[1] - vals[0]) / (2 * eta)))
        if self.smoke:
            torch.testing.assert_close(
                float(estimate), finite[-1], rtol=2e-5, atol=1e-7
            )
        del grad, r, moved
        shuffled = self.score(model, b, self.gradient(model, c, shuffle=True), z)
        result = dict(mu=mu, z=z, eigenvalues=ev, s=s, g=g, shuffled=shuffled, x=x)
        summary = dict(
            static=pick(s).size(1),
            gradient=pick(g).size(1),
            support=len(s),
            condition=float(ev.max() / ev[-len(s)]),
            mean_style_offset=float((x[:, 0] - x[:, 1]).mean(0).norm()),
            whitening_error=float((s - emp).norm()),
            exact=float(exact),
            jvp=float(estimate),
            finite_difference=finite,
        )
        log("selector", **summary)
        record(self.out / "selector.json", summary)
        save(path, result)
        return result

    def steps_diagnostic(self, model, f):
        z, g = f["z"], f["g"]
        w = policy(g)
        identity = torch.eye(len(g), device=g.device, dtype=g.dtype)
        choices = dict(
            identity=identity,
            gradient=w,
            static=policy(f["s"]),
            shuffled=policy(f["shuffled"]),
        )
        choices.update(
            {
                f"haar_{j}": haar(len(g), w.size(1), 1800 + j, g)
                for j in range(self.draws)
            }
        )
        eval_ids = self.folds["pilot_risk"]
        neg = derange(len(eval_ids), 83)
        initial = self.paired(model, eval_ids)
        base = risk(initial, neg)
        save(self.out / "pilot-features" / "base.pt", {"x": initial.cpu()})
        size = norm(p.detach() for p in model.parameters())
        for i, ids in enumerate(chunks(self.folds["pilot_updates"], self.batch)):
            path = self.out / f"one-step-{i}.json"
            if path.exists():
                json.loads(path.read_text())
                continue
            result = {"base": base.tolist(), "zero": dict(common=[0.0] * len(base))}
            for name in [*choices, "direct"]:
                if name == "direct":
                    part = self.folds["risk_fit"][i * self.batch : (i + 1) * self.batch]
                    grad = self.gradient(model, part, seed=200 + i)
                else:
                    grad = self.gradient(model, ids, proj=z @ choices[name])
                gn = norm(grad.values())
                if name == "identity":
                    if not gn.item():
                        result["skipped"] = True
                        break
                    eta = size * 1e-5 / gn
                    result["eta"] = float(eta)
                data = {"norm": float(gn)}
                for tag, step in [
                    ("common", eta),
                    ("matched", size * 1e-5 / gn.clamp_min(1e-25)),
                ]:
                    if not gn.item() and tag == "matched":
                        continue
                    moved = {
                        k: p.detach() - step * grad[k]
                        for k, p in model.named_parameters()
                    }
                    features = self.paired(model, eval_ids, moved)
                    data[tag] = (base - risk(features, neg)).tolist()
                    save(
                        self.out / "pilot-features" / f"{i}-{name}-{tag}.pt",
                        {"x": features.cpu()},
                    )
                    del moved
                result[name] = data
                del grad
            record(path, result)
            log("one-step", batch=i)

    def stability(self, model, f):
        z = f["z"]
        for seed in range(74, 75 if self.smoke else 84):
            path = self.out / f"blocks-{seed}.json"
            if path.exists():
                json.loads(path.read_text())
                continue
            rng = np.random.default_rng(seed)
            indices = [
                rng.permutation(self.folds[k]) for k in ("selector_fit", "risk_fit")
            ]
            result = {}
            for m in [4] if self.smoke else [512, 256, 128]:
                for key in ("s", "g"):
                    if (
                        key == "g"
                        and 2 * m < z.size(1)
                        and not (seed == 74 and m == 256)
                        and not self.smoke
                    ):
                        result[f"g{m}"] = {
                            "structural_zero_modes_at_least": z.size(1) - 2 * m
                        }
                        continue
                    mats = []
                    for j in range(4):
                        a, b = (ids[j * m : (j + 1) * m] for ids in indices)
                        if key == "s":
                            mats.append(
                                scores((self.paired(model, a) - f["mu"]) @ z)[0]
                            )
                        else:
                            mats.append(
                                self.score(
                                    model, a, self.gradient(model, b, seed=seed + j), z
                                )
                            )
                    result[f"{key}{m}"] = [
                        stability_pair(*mats[:2]),
                        stability_pair(*mats[2:]),
                    ]
            record(path, result)
            log("stability", seed=seed)

    def diagnostics(self):
        self.training_data()
        m = self.model(double=True)
        f = self.select(m)
        if self.device == "cuda":
            args = self.clean(self.folds["selector_fit"][:4])
            model = self.model()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                mixed = model(*args).float()
            with torch.no_grad():
                full = model(*args)
            record(
                self.out / "precision.json",
                dict(
                    max_abs=float((full - mixed).abs().max()),
                    mean_cos=float(F.cosine_similarity(full, mixed).mean()),
                ),
            )
            del model
        self.stability(m, f)
        self.steps_diagnostic(m, f)
        if not (self.out / "synthetic.json").exists():
            record(self.out / "synthetic.json", synthetic(self.smoke))

    def head(self, arm, f, seed):
        torch.manual_seed(seed)
        d = self.d
        if arm.startswith("mlp"):
            width = 32 if self.smoke else (512 if arm == "mlp_narrow" else 2048)
            out = 8 if self.smoke else 256
            layers = []
            for _ in range(1 if arm == "mlp_shallow" else 2):
                layers.extend(
                    [
                        nn.Linear(d, width, bias=False),
                        nn.BatchNorm1d(width)
                        if arm == "mlp_bn"
                        else nn.LayerNorm(width),
                        nn.GELU(),
                    ]
                )
                d = width
            return nn.Sequential(*layers, nn.Linear(width, out)).to(self.device)
        if arm == "identity_raw":
            return nn.Identity()
        z = f["z"]
        white = nn.Linear(d, z.size(1)).to(self.device).requires_grad_(False)
        white.weight.copy_(z.T)
        white.bias.copy_(-f["mu"] @ z)
        if arm == "identity_white":
            return white
        a = f["s" if "static" in arm else "g"]
        w = pick(a, 256) if arm == "fixed_top_G_256" else policy(a)
        if arm.startswith("haar"):
            w = haar(len(a), w.size(1), seed + 17000, a)
        select = nn.Linear(len(a), w.size(1), bias=False).to(self.device)
        with torch.no_grad():
            select.weight.copy_(w.T)
        select.requires_grad_(arm == "learned_G")
        return nn.Sequential(white, select)

    def training_head(self, arm, seed):
        return self.head(arm, read(self.out / "selector.pt", self.device), seed)

    def training_config(self, head):
        return TRAIN

    def train(
        self,
        arm,
        seed,
        pilot=False,
        interrupt=None,
        *,
        stop_at=None,
        first_gradient=False,
    ):
        root = self.out / ("pilots" if pilot else "runs") / f"{seed}-{arm}"
        if first_gradient and (root.exists() or pilot or stop_at is not None):
            raise ValueError("First gradients require a clean analysis directory")
        summary = root / "run.json"
        if stop_at is not None and not summary.exists():
            if pilot or not 0 < stop_at < self.steps:
                raise ValueError("Expected an intermediate training step")
            summary = root / "partial.json"
        if summary.exists():
            prior = json.loads(summary.read_text())
            if (prior["tag"], prior["arm"], prior["seed"]) != (self.tag, arm, seed):
                raise ValueError("Mismatched cached result")
            if pilot:
                return prior
            last = prior["intermediate_checkpoints"][-1]
            expected = self.steps if summary.name == "run.json" else stop_at
            if (
                last["step"] != expected
                or digest(root / last["path"]) != last["sha256"]
            ):
                raise ValueError("Invalid cached checkpoint")
            return prior
        model = self.model()
        # Keep the same attention implementation and dropout path during replay.
        model.model.set_attn_implementation("eager")
        head = self.training_head(arm, seed)
        config = self.training_config(head)
        net = nn.Sequential(model, head)
        criterion = build_loss(TRAIN["loss_name"], **TRAIN["loss_kwargs"])
        optimizer = torch.optim.AdamW(
            [
                {"params": model.parameters()},
                {"params": [p for p in head.parameters() if p.requires_grad]},
            ],
            weight_decay=TRAIN["weight_decay"],
        )
        steps = (2 if self.smoke else 8) if pilot else self.steps
        warm = 1 if self.smoke else TRAIN["warmup_steps"]
        milestones = set([0, 1, 2] if self.smoke else CFG["compute"]["checkpoints"])
        pool = self.folds["pilot_updates"] if pilot else self.all_ids
        trace, checks, start = [], [], 0
        state = root / "resume.pt"
        torch.manual_seed(seed)
        if state.exists():
            ck = read(state)
            if (ck["tag"], ck["arm"], ck["seed"]) != (self.tag, arm, seed):
                raise ValueError("Incompatible resume")
            net.load_state_dict(ck["net"])
            optimizer.load_state_dict(ck["optimizer"])
            torch.set_rng_state(ck["cpu"])
            if self.device == "cuda":
                torch.cuda.set_rng_state(ck["cuda"])
            start, trace, checks = ck["step"], ck["trace"], ck["checks"]
            del ck
            log("resumed", seed=seed, arm=arm, step=start)

        def snapshot(step):
            dest = root / f"step-{step}/model.safetensors"
            atomic(dest, lambda tmp: save_file(net.state_dict(), str(tmp)))
            record(
                dest.with_name("config.json"),
                dict(
                    arm=arm,
                    seed=seed,
                    step=step,
                    tag=self.tag,
                    encoder=self.rev,
                    train=config,
                ),
            )
            checks.append(
                dict(
                    step=step,
                    path=str(dest.relative_to(root)),
                    sha256=digest(dest),
                    revision=self.tag["code"],
                )
            )

        if not start and not pilot and not first_gradient:
            snapshot(0)
        start_time = time.monotonic()
        # A phase boundary must never change the denominator of the LR schedule.
        if stop_at is not None and (stop_at not in milestones or start > stop_at):
            raise ValueError("Invalid phase boundary")
        for it in range(start, stop_at or steps):
            net.train()

            # Deterministic epoch permutations, including the batch crossing an epoch boundary.
            def order(epoch):
                return np.random.default_rng([seed, epoch, int(pilot)]).permutation(
                    pool
                )

            epoch, offset = divmod(it * self.batch, len(pool))
            batch = order(epoch)[offset : offset + self.batch]
            if len(batch) < self.batch:
                batch = np.r_[batch, order(epoch + 1)[: self.batch - len(batch)]]
            tok = self.tokenizer
            ids, mask = _sample_cropped_token_views(
                self.tokens,
                batch,
                n_views=8,
                n_global=2,
                gscale=(0.5, 1.0),
                lscale=(0.15, 0.5),
                mask_ratio=0.15,
                max_length=128,
                cls_id=tok.cls_token_id,
                sep_id=tok.sep_token_id,
                mask_id=tok.mask_token_id,
                pad_id=tok.pad_token_id,
                rng=np.random.default_rng([seed, it, 33]),
            )
            scale = (
                1
                if pilot
                else min(
                    (it + 1) / warm,
                    (1 + math.cos(math.pi * max(0, it - warm) / (steps - warm))) / 2,
                )
            )
            for group, lr in zip(
                optimizer.param_groups,
                [TRAIN["backbone_lr"], TRAIN["head_lr"]],
                strict=True,
            ):
                group["lr"] = lr * scale
            optimizer.zero_grad(set_to_none=True)
            # Replay identical RNG when backpropagating the full-batch covariance through microbatches.
            chunk_size = 8 if self.smoke else 128
            args = [
                (x.to(self.device), m.to(self.device))
                for x, m in zip(
                    ids.split(chunk_size), mask.split(chunk_size), strict=True
                )
            ]
            states, parts = [], []

            def encode(pair):
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"
                ):
                    return model(*pair).float()

            for pair in args:
                states.append(
                    (
                        torch.get_rng_state(),
                        torch.cuda.get_rng_state() if self.device == "cuda" else None,
                    )
                )
                with torch.no_grad():
                    parts.append(encode(pair))
            h = torch.cat(parts).detach().requires_grad_()
            y = head(h)
            if first_gradient:
                y.retain_grad()
            loss = criterion(y.reshape(8, self.batch, -1))
            loss.backward()
            after = (
                torch.get_rng_state(),
                torch.cuda.get_rng_state() if self.device == "cuda" else None,
            )
            for pair, (cpu, gpu), dh, original in zip(
                args, states, h.grad.split(chunk_size), parts, strict=True
            ):
                torch.set_rng_state(cpu)
                if gpu is not None:
                    torch.cuda.set_rng_state(gpu)
                replay = encode(pair)
                if it == start:
                    torch.testing.assert_close(
                        replay.detach(), original, rtol=1e-4, atol=1e-5
                    )
                replay.backward(dh)
            torch.set_rng_state(after[0])
            if after[1] is not None:
                torch.cuda.set_rng_state(after[1])
            gn = nn.utils.clip_grad_norm_(
                net.parameters(), TRAIN["clip_grad"], error_if_nonfinite=True
            )
            if first_gradient:
                # Capture only the first backward pass, before any update or snapshot.
                return net, optimizer, h, y.grad, loss.detach(), gn
            optimizer.step()
            step = it + 1
            trace.append([step, float(loss.detach()), float(gn), scale])
            if step in milestones or step % 25 == 0:
                with torch.no_grad():
                    for label, features in (("encoder", h), ("head", y)):
                        centered = features - features.mean(0)
                        cov = centered.T @ centered
                        log(
                            "rank",
                            arm=arm,
                            step=step,
                            side=label,
                            width=cov.size(0),
                            participation=float(
                                cov.trace().square()
                                / cov.square().sum().clamp_min(1e-30)
                            ),
                            spread=float(centered.square().mean().sqrt()),
                        )
                log(
                    "pilot" if pilot else "train",
                    arm=arm,
                    seed=seed,
                    step=step,
                    loss=trace[-1][1],
                    norm=trace[-1][2],
                    seconds=time.monotonic() - start_time,
                )
            if not pilot and step in milestones:
                snapshot(step)
            if not pilot and (
                step % 50 == 0
                or step in (1, 8, 32)
                or step == interrupt
                or step == stop_at
            ):
                save(
                    state,
                    dict(
                        tag=self.tag,
                        seed=seed,
                        arm=arm,
                        step=step,
                        trace=trace,
                        checks=checks,
                        net=net.state_dict(),
                        optimizer=optimizer.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state()
                        if self.device == "cuda"
                        else None,
                    ),
                )
                if step == interrupt:
                    return None
        model.eval()
        result = dict(
            tag=self.tag,
            seed=seed,
            arm=arm,
            trace=trace,
            intermediate_checkpoints=checks,
            resolved_config=config,
            train_code_commit=self.tag["code"],
        )
        if pilot:
            x = self.paired(model, self.folds["pilot_risk"])
            save(root / "features.pt", {"x": x.cpu()})
            result["pilot_risk"] = float(risk(x, derange(len(x), 83)).mean())
        record(summary, result)
        if stop_at is None and state.exists():
            state.unlink()
        return result

    def full(self):
        self.training_data()
        for seed in self.seed_list:
            for arm in PILOTS:
                self.train(arm, seed, pilot=True)
        log("pilots_complete")
        for seed in self.seed_list:
            for arm in ARMS:
                self.train(arm, seed)

    @torch.no_grad()
    def encode(self, model, texts, layer=False):
        results = []
        for block in chunks(texts, 64):
            ids, mask = self.inputs(block)
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=self.device == "cuda" and not layer,
            ):
                hs = model.model(
                    input_ids=ids, attention_mask=mask, output_hidden_states=True
                ).hidden_states
            levels = [1, 2] if self.smoke else CFG["evaluation"]["layers"]
            results.append(torch.stack([hs[i][:, 0] for i in levels], dim=1).cpu())
        return torch.cat(results)

    def evaluate(self, test=False):
        rows, arrays = load_dataset(self.root)
        split = "test" if test else "val"
        ready = self.out / "validation.json"
        if test and not ready.exists():
            raise RuntimeError("Complete validation first")
        if self.smoke:
            for key in ("val", "test"):
                ix = [i for i, r in enumerate(rows[key]) if r["block"] < 8]
                rows[key] = [rows[key][i] for i in ix]
                for suffix in ("signal", "fft", "mantis"):
                    arrays[key + "_" + suffix] = arrays[key + "_" + suffix][ix]
            rows["fit"] = rows["fit"][:32]
            rows["ssl"] = rows["ssl"][:32]
            for suffix in ("signal", "fft", "mantis"):
                arrays["fit_" + suffix] = arrays["fit_" + suffix][:32]
        scopes = [r["scope"] for r in rows[split]]
        outputs = self.out / split
        index = {}
        names = [f"{seed}-{arm}" for seed in self.seed_list for arm in ARMS]
        for name in ["initial", "random", *names]:
            report = outputs / f"{name}.json"
            if report.exists():
                index[name] = json.loads(report.read_text())[
                    "technical_to_plain_cosine"
                ]["r_at_10"]
                continue
            if name in names:
                folder = self.out / "runs" / name
                run = json.loads((folder / "run.json").read_text())
                meta = run["intermediate_checkpoints"][-1]
                ck = folder / meta["path"]
                if run["tag"] != self.tag or digest(ck) != meta["sha256"]:
                    raise ValueError("Checkpoint mismatch")
                m = self.model(random=True)
                m.load_state_dict(
                    {k[2:]: v for k, v in load_file(ck).items() if k.startswith("0.")}
                )
            else:
                m = self.model(random=name == "random")
            cache = {}

            def encode(texts, m=m, cache=cache):
                key = tuple(texts)
                if key not in cache:
                    cache[key] = self.encode(m, texts).float().numpy()
                return cache[key][:, -1]

            data = paired_v2.evaluate(rows, arrays, encode, test=test)
            a, b = [cache[tuple(r["views"][j] for r in rows[split])] for j in range(2)]
            data["technical_to_plain_cosine"] = paired_v2.recall(
                a[:, -1], b[:, -1], scopes, cosine=True, details=True
            )
            data["layers"] = [
                paired_v2.recall(a[:, i], b[:, i], scopes, cosine=True)
                for i in range(a.shape[1])
            ]
            if name == "initial":
                data["controls"] = paired_v2.controls(
                    rows["ssl"], rows[split], a[:, -1], b[:, -1]
                )
                f = read(self.out / "selector.pt", self.device)
                m = self.model(double=True)
                raw = torch.stack(
                    [
                        self.encode(m, [r["views"][j] for r in rows[split]], True)[
                            :, -1
                        ]
                        for j in range(2)
                    ],
                    dim=1,
                ).to(self.device)
                data["reconstruction"] = reconstruction(
                    (raw - f["mu"]) @ f["z"], f["x"], self.draws
                )
                self.training_data()
                mu, z, _ = whiten(
                    self.paired(m, self.folds["coordinate_fit"]), shrink=True
                )
                x = (self.paired(m, self.folds["selector_fit"]) - mu) @ z
                data["shrink"] = reconstruction((raw - mu) @ z, x, self.draws)
                data["scopes"] = scopes
                data["blocks"] = [r["block"] for r in rows[split]]
            # Private evaluation features allow additional CPU controls without refitting BERT.
            feats = {}
            for key in ("fit", "val", split):
                for j in (0, 1):
                    texts = tuple(r["views"][j] for r in rows[key])
                    feats[f"{key}_{j}"] = torch.from_numpy(cache[texts][:, -1].copy())
            save(outputs / f"{name}.pt", feats)
            record(report, data)
            index[name] = data["technical_to_plain_cosine"]["r_at_10"]
            log("evaluated", arm=name, split=split)
        if test:
            if set(json.loads(ready.read_text())["scores"]) != set(index):
                raise ValueError("Validation/test arms differ")
            self.summarize(outputs)
        else:
            means = {
                a: np.mean([index[f"{s}-{a}"] for s in self.seed_list]) for a in ARMS
            }
            record(ready, dict(scores=index, winner=max(means, key=means.get)))

    def summarize(self, outputs):
        info = json.loads((outputs / "initial.json").read_text())
        blocks = np.asarray(info["blocks"])
        scopes = np.asarray(info["scopes"])
        unique = np.unique(blocks)
        rng = np.random.default_rng(74)
        samples = rng.integers(len(unique), size=(2000, len(unique)))

        def intervals(values):
            out = {}
            for scope in ("all", "familiar", "novel"):
                mask = (
                    scopes == scope
                    if scope != "all"
                    else np.ones(len(scopes), dtype=bool)
                )
                if not np.array_equal(np.unique(blocks[mask]), unique):
                    raise ValueError("Incomplete matched blocks for " + scope)
                grouped = np.array(
                    [values[mask & (blocks == b)].mean() for b in unique]
                )
                out[scope] = dict(
                    mean=float(grouped.mean()),
                    ci95=np.quantile(grouped[samples].mean(1), [0.025, 0.975]).tolist(),
                )
            return out

        def credits(arm):
            return np.asarray(
                [
                    json.loads((outputs / f"{s}-{arm}.json").read_text())[
                        "technical_to_plain_cosine"
                    ]["credit_at_10"]
                    for s in self.seed_list
                ]
            )

        dif = credits("fixed_G") - credits("haar_rank_G")
        recon = info["reconstruction"]
        error = (
            np.mean([v for k, v in recon.items() if k.startswith("haar_")], 0)
            - recon["selected"]
        )
        record(
            self.out / "results.json",
            dict(
                training_gain=intervals(dif.mean(0)),
                by_seed=dif.mean(1).tolist(),
                reconstruction_gain=intervals(error),
                conditioned_on="fixed trained models and gallery",
                smoke=self.smoke,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["verify", "diagnostics", "train", "val", "test"]
    )
    parser.add_argument("--dataset-v2", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "verify":
        rows, _ = load_dataset(args.dataset_v2)
        log("verified", counts={k: len(r) for k, r in rows.items()})
        return
    torch.set_float32_matmul_precision("highest")
    device = "cpu" if args.smoke else "cuda"
    s = Study(args.dataset_v2, args.output, args.smoke, device)
    log("starting", stage=args.stage, device=device, smoke=args.smoke)
    if args.stage == "diagnostics":
        s.diagnostics()
    elif args.stage == "train":
        s.full()
    else:
        s.evaluate(test=args.stage == "test")
    log("complete", stage=args.stage)


if __name__ == "__main__":
    main()
