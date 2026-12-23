"""Forecast encoder cosine stretch with one backward pass. No training or paired data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from . import gradient_audit as ga
from .projector_math import derange
from .projectors import ARMS, TRAIN, Study, digest, log, read, record
from .stretch_gallery import panel

PILOT = "fbd03236cbeafefc6dd93dc9e510b9d29ce873f2"


class Contrast:
    """OLS over a fixed support. Foils are symmetric in both semantic panels."""

    def __init__(self, base: Tensor, exclude: Tensor):
        self.keep = ~torch.eye(len(base), dtype=torch.bool, device=base.device)
        self.keep.scatter_(1, exclude, False)
        self.foils = exclude
        x = base.detach()[self.keep]
        if len(x) < 2 or not x.std() > 0:
            raise ValueError("A nonconstant reference is required")
        x = x - x.mean()
        self.weight = x / x.square().sum()
        self.m0 = self.gap(base.detach()) if exclude.numel() else None

    def gap(self, s: Tensor) -> Tensor:
        return ga.margins((s + s.T) / 2, self.foils).mean()

    def slope(self, s: Tensor) -> Tensor:
        y = s[self.keep]
        return (y - y.mean()) @ self.weight

    def residual(self, s: Tensor) -> Tensor:
        return (self.gap(s) - self.slope(s) * self.m0) / s[self.keep].std(correction=0)


class Probe:
    def __init__(self, study: Study, model: nn.Module, rows: list, semantic: bool):
        self.batches = ga.load_rows(study, [v for row in rows for v in row["views"]])
        s = self.matrix(model)
        self.blocks = None
        if semantic:
            self.blocks = torch.tensor([r["block"] for r in rows], device=s.device)
            foils = torch.tensor([r["foils"] for r in rows], device=s.device)
        else:
            near = s.clone().fill_diagonal_(-torch.inf).argmax(1)
            foils = torch.stack(
                [near, torch.tensor(derange(len(rows), 749), device=s.device)], 1
            )
        self.metric = Contrast(s, foils)
        if not semantic:
            # Primary support matches the reversal audit. Also report all off-diagonals.
            self.all_pairs = Contrast(s, foils[:, :0])

    def matrix(self, model: nn.Module) -> Tensor:
        return ga.similarities(ga.encode(model, self.batches).double())

    def gradient(self, model: nn.Module) -> dict:
        x = ga.encode(model, self.batches).requires_grad_()
        s = ga.similarities(x.double())
        value = self.metric.slope(s) if self.blocks is None else self.metric.residual(s)
        (dx,) = torch.autograd.grad(value, x)
        model.zero_grad(set_to_none=True)
        for pair, v in zip(
            self.batches,
            dx.flatten(0, 1).split([len(b[0]) for b in self.batches]),
            strict=True,
        ):
            model(*pair).backward(v)
        g = {
            k: p.grad.detach()
            for k, p in model.named_parameters()
            if p.grad is not None
        }
        model.zero_grad(set_to_none=True)
        return g

    def measure(self, model: nn.Module) -> dict:
        s = self.matrix(model)
        m = self.metric
        out = dict(b=float(m.slope(s)), sd=float(s[m.keep].std(correction=0)))
        if not out["sd"] > 0:
            raise ValueError("Degenerate score matrix")
        if self.blocks is None:
            out["all_b"] = float(self.all_pairs.slope(s))
        else:
            avg, blocks = ga.scores(s, m.foils, self.blocks)
            out.update(avg, residual=float(m.residual(s)), blocks=blocks)
            for row in [out, *blocks]:
                row["standard"] = row["margin"] / out["sd"]
        return out


class Replay(Study):
    def training_head(self, arm: str, seed: int) -> nn.Module:
        if arm in ga.NEW:
            return ga.make_head(arm, self.d, seed).to(self.device)
        if arm == "polar_G":
            white, select = self.head("fixed_G", self.selector, seed)
            w = select.weight.double() @ white.weight.double()
            u, s, v = torch.linalg.svd(w, full_matrices=False)
            if not s.min() > 0:
                raise ValueError("Expected full row rank")
            flat = nn.Linear(self.d, len(s)).requires_grad_(False).to(white.weight)
            flat.weight.copy_(u @ v)
            flat.bias.copy_(-flat.weight @ self.selector["mu"].to(flat.weight))
            return flat
        return self.head(arm, self.selector, seed)


def dot(a: dict, b: dict) -> Tensor:
    return torch.stack([(v.double() * b[k]).sum() for k, v in a.items()]).sum()


def displacements(model: nn.Module, group: dict, clip: float) -> dict:
    """Compare directions at equal encoder norm before adding common weight decay."""
    g = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    lr, eps = group["lr"], group["eps"]
    adam = {k: -lr * v / (v.abs() + eps) for k, v in g.items()}
    norm = dot(adam, adam).sqrt()
    ratio = norm / dot(g, g).sqrt()
    return dict(
        adam=adam,
        sgd={k: -ratio * v for k, v in g.items()},
        unclipped={k: -lr * v / (v.abs() + eps * clip) for k, v in g.items()},
        decay={
            k: -lr * group["weight_decay"] * p.detach()
            for k, p in model.named_parameters()
            if k in g
        },
    )


def projection(target: dict, steps: dict) -> dict:
    out = {key: float(dot(target, d)) for key, d in steps.items()}
    out["total"] = out["adam"] + out["decay"]
    out["target_norm"] = float(dot(target, target).sqrt())
    layers = {}
    for k, v in steps["adam"].items():
        layer = k.split(".")[3] if ".layer." in k else "embed"
        layers[layer] = layers.get(layer, 0) + (v.double() * target[k]).sum()
    out["layers"] = {k: float(v) for k, v in layers.items()}
    return out


def predict(
    study: Replay, arm: str, seed: int, model: nn.Module, probes: list, targets: list
) -> dict:
    net, opt, h, dy, loss, gn = study.train(arm, seed, first_gradient=True)
    clip = min(1.0, TRAIN["clip_grad"] / (float(gn) + 1e-6))
    group = opt.param_groups[0]
    steps = displacements(net[0], group, clip)
    g = {k: p.grad for k, p in net[0].named_parameters() if p.grad is not None}
    # Recalibrate frozen BN buffers to the actual batch (convert running variance to population variance).
    # This is a conditional local spectrum. The two gains use full joint backprop.
    head = net[1]
    with torch.no_grad():
        for layer in head.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.momentum = 1.0
        head.train()(h.detach())
        for layer in head.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.running_var.mul_((len(h) - 1) / len(h))
    head.eval()
    spectra = []
    for row in h.detach()[:: len(h) // 4]:
        jac = torch.autograd.functional.jacobian(
            lambda x: head(x[None])[0], row, vectorize=True
        )
        spectra.append(torch.linalg.svdvals(jac.double()))
    s = torch.stack(spectra)
    out = dict(
        loss=float(loss),
        gn=float(gn),
        lr=group["lr"],
        clip=clip,
        input_gain=float(h.grad.norm() / dy.norm()),
        encoder_gain=float(dot(g, g).sqrt() / clip / h.grad.norm()),
        spectral_norm=float(s[:, 0].mean()),
        stable_rank=float((s.square().sum(1) / s[:, 0].square()).mean()),
        length=float(dot(steps["adam"], steps["adam"]).sqrt()),
        scale=projection(targets[0], steps),
        shape=projection(targets[1], steps),
        virtual={},
    )
    # A disposable eval model, always displaced from the same original weights.
    with torch.no_grad():
        base = dict(net[0].named_parameters())
        for mult in [-2, 1, 2, 3, 10, 36]:
            for k, p in model.named_parameters():
                if k in g:
                    p.copy_(base[k] + mult * (steps["adam"][k] + steps["decay"][k]))
            out["virtual"][str(mult)] = [
                float(probes[0].metric.slope(probes[0].matrix(model))) - 1,
                float(probes[1].metric.residual(probes[1].matrix(model))),
            ]
        model.load_state_dict(net[0].state_dict())
    return out


def sources(a: argparse.Namespace, study: Replay) -> list:
    if (
        not a.smoke
        and json.loads((a.pilot / "identity-74.json").read_text())["code"] != PILOT
    ):
        raise ValueError("Unexpected matched-head revision")
    for identity in [a.archive / "identity.json", a.pilot / "identity-74.json"]:
        if json.loads(identity.read_text())["allocation"] != study.tag["allocation"]:
            raise ValueError("Training split mismatch")
    return ga.manifest(a.archive, "A", False, a.smoke) + ga.manifest(
        a.pilot, "B", not a.smoke, a.smoke, seeds=[74]
    )


def restore(
    model: nn.Module, root: Path, entry: dict, initial_head: nn.Module | None = None
) -> None:
    path = root / entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError("Corrupt snapshot")
    state = load_file(path)
    if initial_head is not None:
        reference = {k[2:]: v for k, v in state.items() if k.startswith("1.")}
        torch.testing.assert_close(
            {k: v.cpu() for k, v in initial_head.state_dict().items()}, reference
        )
    model.load_state_dict(
        {k[2:]: v for k, v in state.items() if k.startswith("0.")}, strict=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "archive", "pilot"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    out = a.out
    record(out / "panels.json", dict(dev=panel(False), transfer=panel(True)))
    study = Replay(
        a.data,
        out / "provenance",
        a.smoke,
        "cpu" if a.smoke else "cuda",
        extra_tag=dict(
            panels=digest(out / "panels.json"),
            script=digest(Path(__file__)),
            selector=digest(a.archive / "selector.pt"),
        ),
    )
    study.training_data()
    study.selector = read(a.archive / "selector.pt", study.device)
    ids = study.folds["unused_in_diagnostics"][:256]
    model = study.model().eval()
    ssl = Probe(study, model, [dict(views=study.text[i][:2]) for i in ids], False)
    dev = Probe(study, model, panel(False), True)
    probes = [ssl, dev]
    targets = [p.gradient(model) for p in probes]
    if set(ARMS).intersection(ga.NEW):
        raise ValueError("Ambiguous cohort")
    predictions = {}
    overlap = {}
    for seed in study.seed_list:
        order = np.random.default_rng([seed, 0, 0]).permutation(study.all_ids)
        overlap[seed] = [
            len(np.intersect1d(ids, order[: t * study.batch])) for t in (1, 2, 4, 8)
        ]
        for arm in ARMS + ["polar_G"] + (ga.NEW if seed == 74 else []):
            key = f"{seed}-{arm}"
            pred = out / "predictions" / (key + ".json")
            if not pred.exists():
                record(pred, predict(study, arm, seed, model, probes, targets))
            predictions[key] = json.loads(pred.read_text())
            log("prediction", run=key)
    record(
        out / "forecast.json", dict(tag=study.tag, overlap=overlap, rows=predictions)
    )
    frozen = digest(out / "forecast.json")
    log("frozen", sha=frozen)
    del targets
    runs = sources(a, study)
    times = [1] if a.smoke else [1, 2, 4, 8]
    start = {k: p.detach().clone() for k, p in model.named_parameters()}
    early = {"initial": dict(train=ssl.measure(model), dev=dev.measure(model))}
    traces = {}
    for root, seed, arm, entries in runs:
        key = root.name
        manifest = root / "run.json"
        traces[key] = json.loads(
            (manifest if manifest.exists() else root / "partial.json").read_text()
        )["trace"][: times[-1]]
        if not a.smoke and [x[3] for x in traces[key]] != [
            i / TRAIN["warmup_steps"] for i in range(1, 9)
        ]:
            raise ValueError("Warmup mismatch")
        log(
            "trace",
            run=key,
            loss_delta=predictions[key]["loss"] - traces[key][0][1],
            norm_delta=predictions[key]["gn"] - traces[key][0][2],
        )
        early[key] = {}
        for entry in entries:
            t = entry["step"]
            if t == 0:
                restore(model, root, entry, study.training_head(arm, seed))
                if any(
                    not torch.equal(p, start[k]) for k, p in model.named_parameters()
                ):
                    raise ValueError("Encoder mismatch at initialization")
            if t not in times:
                continue
            dest = out / "early" / key / f"{t}.json"
            if not dest.exists():
                restore(model, root, entry)
                record(
                    dest,
                    dict(
                        train=ssl.measure(model),
                        dev=dev.measure(model),
                        source=entry["sha256"],
                    ),
                )
            row = json.loads(dest.read_text())
            if row["source"] != entry["sha256"]:
                raise ValueError("Early source mismatch")
            early[key][t] = row
        log("early", run=key)
    record(out / "early.json", dict(forecast=frozen, traces=traces, rows=early))
    locked = digest(out / "early.json")
    log("locked", sha=locked)
    model.load_state_dict(start, strict=True)
    test = Probe(study, model, panel(True), True)
    end = {"initial": test.measure(model)}
    for root, _seed, _arm, entries in runs:
        end[root.name] = {}
        for entry in entries:
            t = entry["step"]
            if t in ([2] if a.smoke else [32, 1000]):
                restore(model, root, entry)
                end[root.name][t] = dict(test.measure(model), source=entry["sha256"])
        log("endpoint", run=root.name)
    record(out / "transfer.json", dict(early=locked, rows=end))
    log("complete", sha=digest(out / "transfer.json"))


if __name__ == "__main__":
    main()
