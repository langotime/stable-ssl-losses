"""Score training-head trajectories without updating the encoder or reading paired data."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor, nn

from .gradient_gallery import gallery
from .gradient_train import ARMS as NEW
from .gradient_train import make_head
from .projector_math import derange, whiten
from .projectors import ARMS, CFG, SPEC, TRAIN, Study, chunks, digest, log, read, record

HISTORICAL = "73ca6f4521d5255355c9142865303566839a31f4"


def similarities(x: Tensor) -> Tensor:
    """Technical queries against every plain caption, using raw encoder CLS."""
    a, b = F.normalize(x, dim=-1).unbind(1)
    return a @ b.T


def margins(s: Tensor, foils: Tensor) -> Tensor:
    return s.diag()[:, None] - s.gather(1, foils)


def loss(s: Tensor, foils: Tensor) -> Tensor:
    """Smooth auxiliary text risk for a local Taylor check only."""
    return F.softplus(-margins(s, foils)).mean()


def scores(s: Tensor, foils: Tensor, blocks: Tensor) -> tuple[dict, list[dict]]:
    """Average over both directions. Use the last position in a tie."""

    def rows(z):
        places = (z >= z.diag()[:, None]).sum(1)
        return torch.cat(
            [
                (places == 1).double()[:, None],
                places.double().reciprocal()[:, None],
                z.diag()[:, None],
                margins(z, foils),
            ],
            1,
        )

    values = (rows(s) + rows(s.T)) / 2

    def means(x):
        r1, mrr, positive, *factors = x.mean(0).tolist()
        return dict(
            r1=r1,
            mrr=mrr,
            agreement=positive,
            margin=sum(factors) / len(factors),
            factors=factors,
        )

    return means(values), [
        means(values[blocks == i]) for i in blocks.unique(sorted=True)
    ]


def effective_rank(x: Tensor) -> float:
    x = x.flatten(0, 1).double()
    s = torch.linalg.svdvals(x - x.mean(0))
    if s.sum() == 0:
        return 0.0
    p = s / s.sum()
    return float((-torch.special.xlogy(p, p).sum()).exp())


def probe_head(head: nn.Module, x: Tensor) -> dict:
    """Hold unit output vectors fixed across rows. Separate batch from frozen BN."""
    x = x.detach().requires_grad_()
    z = head.eval()(x)
    probes = F.normalize(
        torch.randn(4, z.shape[1], generator=torch.Generator().manual_seed(91)), dim=1
    ).to(z)

    def grad(y, u):
        return torch.autograd.grad((y * u).sum(), x, retain_graph=True)[0]

    v = torch.stack([grad(z, u) for u in probes])
    directions = F.normalize(v, dim=-1)
    out = dict(
        vjp_norm=float(v.norm(dim=-1).mean()),
        vjp_dispersion=float(
            (directions - directions.mean(1, keepdim=True)).square().sum(-1).mean()
        ),
    )
    if any(isinstance(layer, nn.BatchNorm1d) for layer in head.modules()):
        # Last operation on this disposable head. Check one-row probe on a fixed diagnostic batch.
        for name in ("fixed", "batch"):
            y = z if name == "fixed" else head.train()(x)
            v = grad(y[0], probes[0])
            out[name + "_cross_norm"] = float(v[1:].norm())
            out[name + "_own_norm"] = float(v[0].norm())
    return out


def load_rows(study: Study, texts: list[str]) -> list[tuple[Tensor, Tensor]]:
    result = []
    for block in chunks(texts, 128):
        ids, mask = study.inputs(block)
        if ids.size(1) == 128:
            raise ValueError("Check for truncation before using this gallery")
        result.append((ids, mask))
    return result


@torch.no_grad()
def encode(model: nn.Module, batches: list) -> Tensor:
    return torch.cat([model(*b) for b in batches]).reshape(
        sum(len(b[0]) for b in batches) // 2, 2, -1
    )


def taylor_base(model: nn.Module, dev: list, foils: Tensor) -> tuple[float, dict]:
    """At the common start only. Exact chain rule through the full gallery."""
    x = encode(model, dev).requires_grad_()
    s = similarities(x.double())
    r = (loss(s, foils) + loss(s.T, foils)) / 2
    (dx,) = torch.autograd.grad(r, x)
    model.zero_grad(set_to_none=True)
    for pair, v in zip(dev, dx.flatten(0, 1).split(128), strict=True):
        model(*pair).backward(v)
    base = {
        k: (p.detach().clone(), p.grad.detach())
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)
    return float(r.detach()), base


def drift(x: Tensor, last: Tensor | None) -> tuple[dict, Tensor]:
    a = F.normalize(x.flatten(0, 1).double(), dim=-1)
    gram = a @ a.T
    return (
        {}
        if last is None
        else {"gram_rms": float((gram - last).square().mean().sqrt())}
    ), gram


def manifest(
    source: Path, cohort: str, early: bool, smoke: bool, *, seeds=None
) -> list:
    runs = []
    reference = None
    for seed in [74] if smoke else (seeds or TRAIN["seeds"]):
        tag = "identity.json" if cohort == "A" else f"identity-{seed}.json"
        identity = json.loads((source / tag).read_text())
        if reference is None:
            reference = identity
        if (
            identity != reference
            or identity["spec"] != digest(SPEC)
            or identity["smoke"] != smoke
            or identity["release"] != CFG["dataset"]["manifest_sha256"]
            or (cohort == "A" and not smoke and identity["code"] != HISTORICAL)
        ):
            raise ValueError("Unexpected training provenance")
        for arm in ARMS if cohort == "A" else NEW:
            root = source / "runs" / f"{seed}-{arm}"
            path = root / "run.json"
            if early and not path.exists():
                path = root / "partial.json"
            data = json.loads(path.read_text())
            if data["tag"] != identity or data["seed"] != seed or data["arm"] != arm:
                raise ValueError("Unexpected run")
            grid = [0, 1, 2] if smoke else CFG["compute"]["checkpoints"]
            last = (1 if smoke else 32) if early else grid[-1]
            entries = [m for m in data["intermediate_checkpoints"] if m["step"] <= last]
            if [m["step"] for m in entries] != [k for k in grid if k <= last]:
                raise ValueError("Missing snapshots")
            for m in entries:
                if (
                    m["revision"] != identity["code"]
                    or m["path"] != f"step-{m['step']}/model.safetensors"
                    or not (root / m["path"]).is_file()
                ):
                    raise ValueError("Invalid checkpoint")
            runs.append((root, seed, arm, entries))
    return runs


def audit(
    source: Path,
    output: Path,
    dataset: Path,
    cohort: str,
    early: bool,
    smoke: bool,
    device: str,
) -> None:
    runs = manifest(source, cohort, early, smoke)
    study = Study(dataset, output / "provenance", smoke, device)
    train_file = dataset / CFG["dataset"]["training_file"]
    if digest(train_file) != CFG["dataset"]["training_sha256"]:
        raise ValueError("Training split mismatch")
    # Match the historical text-only data. No generator tags or paired files.
    train = [json.loads(row)["views"] for row in train_file.read_text().splitlines()]
    train_ids = study.folds["unused_in_diagnostics"][:256]
    ssl = load_rows(study, [v for i in train_ids for v in train[i][:2]])
    model = study.model().eval()
    base_s = similarities(encode(model, ssl).double())
    near = base_s.fill_diagonal_(-torch.inf).argmax(1)
    rand = torch.tensor(derange(len(near), 749), device=device)
    rows = {key: gallery(key) for key in ["dev", "heldout"]}
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()

    def prepare(key):
        r = rows[key]
        return (
            load_rows(study, [v for a in r for v in [a["technical"], a["plain"]]]),
            torch.tensor([a["foils"] for a in r], device=device),
            torch.tensor([a["block"] for a in r], device=device),
        )

    dev, f, b = prepare("dev")
    if not early:
        endpoint, ef, eb = prepare("heldout")
    r0, base = taylor_base(model, dev, f) if early else (None, None)
    selector = read(source / "selector.pt", device) if cohort == "A" else None
    for root, seed, arm, entries in runs:
        last = None
        for meta in entries:
            step = meta["step"]
            dest = output / root.name / f"{step}.json"
            header = dict(
                arm=arm,
                seed=seed,
                step=step,
                sha256=meta["sha256"],
                gallery_hash=signature,
                evaluator=study.tag["code"],
            )
            if dest.exists():
                previous = json.loads(dest.read_text())
                if any(previous[k] != v for k, v in header.items()):
                    raise ValueError("Incompatible cached scores")
                last = None
                continue
            if not early and step <= (1 if smoke else 32):
                raise ValueError("Run early scoring and prediction first")

            def restore(m, root=root, arm=arm, seed=seed):
                ck = root / m["path"]
                if digest(ck) != m["sha256"]:
                    raise ValueError("Checkpoint digest mismatch")
                head = (
                    study.head(arm, selector, seed)
                    if cohort == "A"
                    else make_head(arm, study.d, seed)
                )
                nn.Sequential(model, head.to(device)).load_state_dict(load_file(ck))
                return head

            if last is None and step > 0:
                restore(entries[entries.index(meta) - 1])
                _, last = drift(encode(model, dev), None)
            head = restore(meta)
            if step == 0 and any(
                not torch.equal(p, base[k][0])
                for k, p in model.named_parameters()
                if k in base
            ):
                raise ValueError("Mismatched encoder at step zero")
            x = encode(model, dev)
            s = similarities(x.double())
            stats, _ = scores(s, f, b)
            diff, last = drift(x, last)
            probe = probe_head(head, x.flatten(0, 1))
            h = encode(model, ssl).double()
            sim = similarities(h)
            ssl_gaps = sim.diag()[:, None] - sim
            i = torch.arange(len(near), device=device)
            stats.update(
                diff,
                **probe,
                rank=effective_rank(x),
                near=float(ssl_gaps[i, near].mean()),
                random=float(ssl_gaps[i, rand].mean()),
            )
            if step == 1:
                # A displacement observed after the update is descriptive only.
                with torch.no_grad():
                    pred = -sum(
                        ((p - base[k][0]) * base[k][1]).sum(dtype=torch.float64)
                        for k, p in model.named_parameters()
                        if k in base
                    )
                stats.update(
                    taylor=float(pred),
                    actual=r0 - float((loss(s, f) + loss(s.T, f)) / 2),
                )
            result = dict(header, metrics=stats)
            if step == (2 if smoke else 1000):
                htest = encode(model, endpoint).double()
                result["heldout"], result["heldout_blocks"] = scores(
                    similarities(htest), ef, eb
                )
                mu, w, _ = whiten(h, shrink=True)
                result["whitened"], _ = scores(similarities((htest - mu) @ w), ef, eb)
            record(dest, result)
            log("scored", seed=seed, arm=arm, step=step, **stats)
    log("audit_finished", cohort=cohort, early=early)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "metrics", "dataset-v2"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cohort", choices=["A", "B"], required=True)
    p.add_argument("--phase", choices=["early", "full"], required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not a.smoke and not os.environ.get("STUDY_COMMIT"):
        raise ValueError("Pin STUDY_COMMIT before running")
    torch.set_float32_matmul_precision("highest")
    audit(
        a.source,
        a.metrics,
        a.dataset_v2,
        a.cohort,
        a.phase == "early",
        a.smoke,
        "cpu" if a.smoke else "cuda",
    )


if __name__ == "__main__":
    main()
