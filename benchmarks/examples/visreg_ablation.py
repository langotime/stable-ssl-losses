"""Paired four-crop VISReg experiment. See benchmarks/README.md for usage."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader

from benchmarks.common.runtime import compute_rankme_and_pr, seed_everything
from benchmarks.vision.data import (
    BatchedGPUVisionAug,
    RamCachedImageFolderDataset,
    SyntheticVisionDataset,
    VisionAugConfig,
    build_crop_only_multicrop_transform,
    build_eval_transform,
    build_multicrop_transform,
)
from benchmarks.vision.forensics import _cosine_knn_acc
from benchmarks.vision.model import VisionJEPAEncoder
from losses import VISRegLoss
from losses._common import mse_view_invariance, sliced_wasserstein_2


def terms(z, loss, seed, live):
    # Keep this experiment out of the public loss API. Both rules use the same forward.
    mu = z.mean(1, keepdim=True)
    x = z - mu
    raw = x.norm(dim=1, keepdim=True) / math.sqrt(z.size(1))
    std = raw.clamp_min(1e-6)
    shape = sliced_wasserstein_2(
        x / (std if live else std.detach()),
        num_slices=loss.num_slices,
        generator=torch.Generator(device=z.device).manual_seed(seed),
    )
    scale, center = (std - 1).square().mean(), mu.square().mean()
    inv = mse_view_invariance(z, n_global=loss.n_global)
    reg = loss.scale_weight * scale + loss.shape_weight * shape + loss.center_weight * center
    return (1 - loss.lamb) * inv + loss.lamb * reg, dict(inv=inv, scale=scale, shape=shape, center=center), raw


def norm(tensors):
    return torch.stack([t.detach().norm() for t in tensors]).norm()


def geometry(z, net, loss, seed):
    # Reuse the actual train-mode graph including dropout and the four-view BN statistics.
    detached, parts, _ = terms(z, loss, seed, False)
    live, alt, _ = terms(z, loss, seed, True)
    torch.testing.assert_close(detached, live)

    def grad(t, inputs):
        return torch.autograd.grad(t, inputs, retain_graph=True)

    d, a, b = (grad(t, z)[0] for t in (parts["shape"], parts["scale"], alt["shape"]))
    params = tuple(net.proj.parameters()) + tuple(net.backbone.parameters())
    n = len(tuple(net.proj.parameters()))
    g, h = grad(detached, params), grad(live, params)
    pg = norm(g[:n])
    delta = norm([x - y for x, y in zip(g[:n], h[:n], strict=True)])
    cg, ch = [(1 / (norm(v) + 1e-6)).clamp(max=1) for v in (g, h)]
    post = norm([cg * x - ch * y for x, y in zip(g[n:], h[n:], strict=True)])
    return dict(
        z_cos=F.cosine_similarity(d.flatten(), a.flatten(), dim=0),
        z_ratio=(d - b).norm() / d.norm().masked_fill(d.norm() == 0, torch.nan),
        weighted_shape=loss.lamb * loss.shape_weight * d.norm(),
        weighted_scale=loss.lamb * loss.scale_weight * a.norm(),
        params_delta=delta,
        params_norm=pg,
        params_full=delta / pg.masked_fill(pg == 0, torch.nan),
        clip_detach=cg,
        clip_live=ch,
        backbone_delta_post=post,
        backbone_norm_post=cg * norm(g[n:]),
    )


class Crops:
    """Seed each CPU crop sequence by epoch and image, independent of worker scheduling."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        index, seed = key
        torch.random.default_generator.manual_seed(seed)
        return self.data[index]


def split(labels, smoke):
    rng = np.random.default_rng(1729)
    ids = [rng.permutation(np.flatnonzero(np.asarray(labels) == k)) for k in sorted(set(labels))]
    n, m = (2, 3) if smoke else (25, 100)
    train, bank, dev = (
        np.concatenate([a[s] for a in ids]).tolist() for s in (slice(n, None), slice(n, n + m), slice(n))
    )
    return train, bank, dev


@torch.no_grad()
def evaluate(net, head, images, labels, nb):
    net.eval()
    head.eval()
    # Deterministic center crops. The probe sees the last post-LN CLS, never the projector.
    h = torch.cat([net.backbone(x) for x in images.split(256)]).float()
    z = net.proj(h)
    logits, y = head(h[nb:]), labels[nb:]
    correct = logits.argmax(1).eq(y)
    out = dict(correct=int(correct.sum()), count=len(y), ce=float(F.cross_entropy(logits, y)))
    for prefix, x in (("cls", h), ("proj", z)):
        out[prefix + "_pr"] = compute_rankme_and_pr(x[nb:].cpu().numpy())["pr_c"]
        out[prefix + "_var"] = float(x[nb:].var(0, correction=0).sum())
    out["knn"] = _cosine_knn_acc(
        h[:nb].cpu().numpy(), labels[:nb].cpu().numpy(), h[nb:].cpu().numpy(), y.cpu().numpy()
    )
    return out, h.cpu(), correct.cpu()


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj))
    temp.replace(path)


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def drawdown(counts):
    peak = p = t = 0
    for i, v in enumerate(counts):
        if v > counts[peak]:
            peak = i
        if counts[peak] - v > counts[p] - counts[t]:
            p, t = peak, i
    recovery = next((i + 1 for i in range(t + 1, len(counts)) if counts[i] >= counts[p]), None)
    return p + 1, t + 1, recovery


def optimizer(net, head, steps, epochs):
    groups = [[], []]
    for name, p in net.named_parameters():
        skip = p.ndim == 1 or any(w in name.lower() for w in ("bias", "norm", "head"))
        groups[int(skip)].append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=groups[0], weight_decay=0.05),
            dict(params=groups[1], weight_decay=0.0),
            dict(params=head.parameters(), weight_decay=1e-7),
        ],
        lr=0.001,
    )
    warmup = steps * min(5, epochs - 1)
    remaining = steps * epochs - warmup

    def cosine(t):
        return 0.001 + 0.999 * 0.5 * (1 + math.cos(math.pi * min(t, remaining) / remaining))

    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.001, total_iters=warmup),
            torch.optim.lr_scheduler.LambdaLR(opt, cosine),
        ],
        milestones=[warmup],
    )
    return opt, sched


def run(args, mode, folder, cfg, data, train, bank, panel, test, *, start=None, until=None, matched=()):
    branch = start is not None
    live = mode == "live"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        return json.loads((folder / "done.json").read_text())
    seed_everything(args.seed)
    smoke = args.smoke
    device = panel[0].device
    batch, epochs = (8, 4) if smoke else (256, 400)
    length = len(train) // batch
    net = VisionJEPAEncoder(**(dict(arch="vit_micro_smoke", img_size=32, proj_dim=16) if smoke else {})).to(device)
    head = nn.Sequential(nn.LayerNorm(net.embed_dim), nn.Linear(net.embed_dim, data.num_classes)).to(device)
    opt, sched = optimizer(net, head, length, epochs)
    loss = VISRegLoss(
        lamb=0.6,
        scale_weight=0.5,
        shape_weight=2.0,
        center_weight=0.5,
        n_global=4,
        num_slices=32 if smoke else 4096,
    )
    order = []
    workers = 0 if smoke else args.workers
    loader = DataLoader(
        Crops(data),
        batch_size=batch,
        sampler=order,
        generator=torch.Generator().manual_seed(args.seed),
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=not smoke,
        multiprocessing_context="spawn" if workers else None,
    )
    aug = None if smoke else BatchedGPUVisionAug(cfg, device=device)
    groups = [tuple(m.parameters()) for m in (net.backbone, net.proj, head)]
    latest = folder / "latest.pt"
    source = latest if latest.exists() else start
    rows, trace, begin = [], [], 0
    before_epoch = None
    recent = {}
    if source:
        state = torch.load(source, weights_only=True, map_location="cpu")
        net.load_state_dict(state["net"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        begin = state["epoch"]
        if source == latest:
            rows, trace, before_epoch = state["epochs"], state["steps"], state["before"]
            recent = {i: x.numpy().tobytes() for i, x in state["window"].items()}
        del state

    def snapshot(ep):
        return dict(
            net=net.state_dict(), head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep
        )

    # Stochastic inputs are indexed by epoch, image and step. Retain eight previous states
    # in host RAM and write only the interesting epochs to the shared filesystem.
    def remember(ep):
        buf = BytesIO()
        torch.save(snapshot(ep), buf)
        recent[ep] = buf.getvalue()

    for ep in range(begin + 1, (until or epochs) + 1):
        tic = time.monotonic()
        net.train()
        head.train()
        key = args.seed * 100003 + ep - 1
        seed_everything(key)
        order[:] = [(int(i), key * len(data) + int(i)) for i in np.random.default_rng(key).permutation(train)]
        metrics = []
        for j, (images, y) in enumerate(loader):
            images = aug(images) if aug else images.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=not smoke):
                cls, z = net(images)
                probe = F.cross_entropy(head(cls.detach()), y.to(device).repeat_interleave(4))
            z = z.float()
            direction = key * length + j
            total, parts, raw = terms(z, loss, direction, live)
            if branch or j == length - 1:
                geo = geometry(z, net, loss, direction)
            (total + probe).backward()
            norms = [norm([p.grad for p in group]) for group in groups]
            gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            before = [[p.detach().clone() for p in group] for group in groups]
            opt.step()
            sched.step()
            updates = [
                norm([p.detach() - x for p, x in zip(group, old, strict=True)])
                for group, old in zip(groups, before, strict=True)
            ]
            s = raw.detach()
            row = dict(
                total=total,
                **parts,
                probe=probe,
                std_min=s.min(),
                std_p01=torch.quantile(s, 0.01),
                std_median=s.median(),
                at_floor=(s <= 1e-6).float().mean(),
                below_one=(s < 1).float().mean(),
                grad_backbone=norms[0],
                grad_proj=norms[1],
                grad_probe=norms[2],
                clip=(1 / (gn + 1e-6)).clamp(max=1),
                lr=z.new_tensor(lr),
                update_backbone=updates[0],
                update_proj=updates[1],
                update_probe=updates[2],
            )
            if branch:
                row.update(geo)
            metrics.append(torch.stack([v.detach() for v in row.values()]))
        trace.extend(
            dict(epoch=ep, step=i + 1, **dict(zip(row, x, strict=True)))
            for i, x in enumerate(torch.stack(metrics).cpu().tolist())
        )
        ev, h, _ = evaluate(net, head, *panel, len(bank))
        ev.update({k: float(x) for k, x in geo.items()})
        rows.append(dict(epoch=ep, **ev))
        print(mode, ep, ev["correct"], "of", ev["count"], "elapsed", round(time.monotonic() - tic, 2), flush=True)
        dest = folder / f"panel-{ep:03}.safetensors"
        save_file({"cls": h, **{k: v.cpu() for k, v in head.state_dict().items()}}, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        if not branch:
            remember(ep)
            counts = [r["correct"] for r in rows]
            p, t, r = drawdown(counts)
            if t == ep and p < t:
                before_epoch = max(p, t - 8)
            elif smoke and before_epoch is None:
                before_epoch = 1  # Exercise restart even on a monotone synthetic curve.
            best = counts.index(max(counts)) + 1
            keep = {best, p, t, r, before_epoch, *matched}
            if ep % 50 == 0 or ep == epochs or ep == until:
                # Recreate any files from a partial interval before advancing the resume pointer.
                for i in keep.intersection(recent):
                    dest = folder / f"epoch-{i:03}.pt"
                    if i > begin or not dest.exists():
                        partial = dest.with_suffix(".tmp")
                        partial.write_bytes(recent[i])
                        partial.replace(dest)
                write_csv(folder / "steps.csv", trace)
                write_csv(folder / "epochs.csv", rows)
                window = {
                    i: torch.frombuffer(bytearray(b), dtype=torch.uint8)
                    for i, b in recent.items()
                    if ep - 8 < i <= ep and ep < epochs and not until
                }
                save_state(
                    latest, dict(**snapshot(ep), epochs=rows, steps=trace, before=before_epoch, window=window)
                )
                del window
            for i in list(recent):
                if i <= ep - 8 and (i not in keep or ep % 50 == 0):
                    del recent[i]
    write_csv(folder / "steps.csv", trace)
    write_csv(folder / "epochs.csv", rows)
    summary = {"first": rows[0]["epoch"], "last": rows[-1]["epoch"]}
    if not branch:
        p, t, r = drawdown([row["correct"] for row in rows])
        summary.update(peak=p, trough=t, recovery=r, before=before_epoch)
    if not branch and not until:
        final, _, correct = evaluate(
            net,
            head,
            torch.cat([panel[0][: len(bank)], test[0]]),
            torch.cat([panel[1][: len(bank)], test[1]]),
            len(bank),
        )
        summary["final"] = final
        np.save(folder / "final.tmp.npy", correct.numpy())
        (folder / "final.tmp.npy").replace(folder / "final_correct.npy")
    write_json(folder / "done.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local imagenette2-160 root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--preflight", action="store_true", help="Replay the second epoch from the first checkpoint and exit"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cpu" if args.smoke else "cuda")
    size = 32 if args.smoke else 128
    cfg = VisionAugConfig(global_img_size=size, blur_kernel_size=3 if args.smoke else 9)
    tf = build_eval_transform(size)
    if args.smoke:
        data = SyntheticVisionDataset(n_samples=32, transform=build_multicrop_transform(cfg))
        test = SyntheticVisionDataset(n_samples=16, seed=26, transform=tf)
    else:
        data = RamCachedImageFolderDataset(
            args.data / "train", transform=build_crop_only_multicrop_transform(cfg), preload_bytes=False
        )
        test = RamCachedImageFolderDataset(args.data / "val", transform=tf, preload_bytes=False)
        if (len(data), len(test)) != (9469, 3925) or data.class_to_idx != test.class_to_idx:
            raise ValueError("Expected ImageNette v2 with matched classes")
    fixed = copy.copy(data)
    fixed.transform = tf
    train, bank, dev = split(data.labels, args.smoke)

    def panel(ds, ids):
        images = torch.stack([ds[i][0] for i in ids])
        return images.to(device), torch.tensor([ds.labels[i] for i in ids], device=device)

    inputs = cfg, data, train, bank, panel(fixed, bank + dev), panel(test, range(len(test)))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        seed=args.seed,
        smoke=args.smoke,
        n_views=4,
        n_global=4,
        bank=bank,
        dev=dev,
        labels=inputs[-2][1].tolist(),
        batch_size=8 if args.smoke else 256,
        epochs=4 if args.smoke else 400,
        num_slices=32 if args.smoke else 4096,
        lamb=0.6,
        weights=[0.5, 2.0, 0.5],
        torch=str(torch.__version__),
        order_sha256=[hashlib.sha256("\n".join(d.rel_paths).encode()).hexdigest() for d in (data, test)],
        code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        package_sha256=os.environ.get("PACKAGE_SHA256"),
    )
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Resume configuration mismatch")
    write_json(path, config)
    if args.preflight:
        run(args, "detach", out / "start", *inputs, until=2, matched=[1])
        run(args, "detach", out / "repeat", *inputs, start=out / "start" / "epoch-001.pt", until=2)

        def epoch_two(mode):
            with (out / mode / "steps.csv").open() as f:
                return [float(r["total"]) for r in csv.DictReader(f) if r["epoch"] == "2"]

        diff = np.abs(np.subtract(epoch_two("start"), epoch_two("repeat")))
        print(
            "Epoch 2 replay loss difference",
            diff[0],
            diff.max(),
            "peak bytes",
            torch.cuda.max_memory_allocated() if not args.smoke else 0,
            flush=True,
        )
        return
    a = run(args, "detach", out / "detach", *inputs)
    match = [a[k] for k in ("before", "peak", "trough", "recovery")]
    if a["before"] is not None:
        source = out / "detach" / f"epoch-{a['before']:03}.pt"
        for mode in ("detach", "live"):
            run(args, mode, out / ("fork-" + mode), *inputs, start=source, until=min(a["last"], a["trough"] + 3))
    run(args, "live", out / "live", *inputs, matched=match)
    print("Completed", args.seed, flush=True)


if __name__ == "__main__":
    main()
