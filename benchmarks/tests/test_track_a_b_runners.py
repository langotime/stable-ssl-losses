"""Benchmark-side regression tests for Track A (Galaxy10/Text) and Track B (BOOM 1D TS) runners."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from benchmarks.text.projector_factorization import (
    build_stage2_head,
    fisher_rao_scr384_jobs,
)
from benchmarks.timeseries.pred_pillai_boom import (
    CTX_LEN,
    FUT_LEN,
    PAIR_LEN,
    ScreenedTrajectorySampler,
    TimeSeriesViTXS,
    prepare_screened_boom_manifest,
)
from benchmarks.vision.data import RamCachedImageFolderDataset, build_eval_transform
from benchmarks.vision.fisher_rao_galaxy10 import (
    MatchedRawMLPProjector,
    build_track_a_projector,
)
from losses import (
    BlockL2Projector,
    MMSELWLoss,
    PredPillaiLWLoss,
    SimplicialHellingerProjector,
)


def test_block_l2_trainer_path_matches_forward_and_unit_block_norms() -> None:
    """Pre-GPU B1 regression: BlockL2Projector.map_logits must apply L2 norm identically to forward()."""
    torch.manual_seed(0)
    proj = BlockL2Projector(
        d_in=32, num_blocks=4, block_dim=8, hidden_dim=64, n_hidden=2, norm="batch", radius=1.0, seed=7
    )
    x1 = torch.randn(16, 32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    proj.eval()
    logits = proj.forward_logits(x1)
    z_train_path = proj.map_logits(logits)
    z_direct = proj(x2)

    assert torch.allclose(z_train_path, z_direct, atol=1e-6)
    blk_norms = z_train_path.reshape(16, 4, 8).norm(dim=-1)
    assert torch.allclose(blk_norms, torch.ones_like(blk_norms), atol=1e-5)

    crit = MMSELWLoss(shrink=True)
    l1 = crit(z_train_path.reshape(4, 4, 32))
    l2 = crit(z_direct.reshape(4, 4, 32))
    assert torch.allclose(l1, l2, atol=1e-6)
    l1.backward()
    l2.backward()
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)


def test_track_a_matched_raw_mlp_has_identity_map_logits_and_exact_init_parity() -> None:
    sem = build_track_a_projector(
        {"kind": "simplicial_hellinger", "d_in": 32, "num_blocks": 4, "block_dim": 8, "hidden_dim": 64, "n_hidden": 2, "norm": "batch", "activation": "gelu", "tau": 1.0, "mode": "hellinger", "seed": 42}
    )
    blk = build_track_a_projector(
        {"kind": "block_l2", "d_in": 32, "num_blocks": 4, "block_dim": 8, "hidden_dim": 64, "n_hidden": 2, "norm": "batch", "activation": "gelu", "radius": 1.0, "seed": 42}
    )
    raw = build_track_a_projector(
        {"kind": "matched_raw_mlp", "d_in": 32, "d_out": 32, "hidden_dim": 64, "n_hidden": 2, "norm": "batch", "activation": "gelu", "seed": 42}
    )
    assert isinstance(sem, SimplicialHellingerProjector)
    assert isinstance(blk, BlockL2Projector)
    assert isinstance(raw, MatchedRawMLPProjector)
    for p1, p2, p3 in zip(sem.parameters(), blk.parameters(), raw.parameters(), strict=True):
        assert torch.equal(p1, p2) and torch.equal(p1, p3)

    x = torch.randn(8, 32)
    raw.eval()
    assert torch.equal(raw.map_logits(raw.forward_logits(x)), raw(x))


def test_galaxy10_non_smoke_ram_cached_dataset_uses_labels(tmp_path: Path) -> None:
    """Pre-GPU B3 regression: RamCachedImageFolderDataset exposes .labels (not .targets)."""
    for cls in ("class_00", "class_01"):
        cdir = tmp_path / cls
        cdir.mkdir()
        for i in range(3):
            img = Image.fromarray(np.full((16, 16, 3), 50 * (i + 1), dtype=np.uint8))
            img.save(cdir / f"img_{i}.png")
    ds = RamCachedImageFolderDataset(tmp_path, transform=build_eval_transform(16), preload_bytes=True)
    assert len(ds) == 6
    assert list(ds.labels) == [0, 0, 0, 1, 1, 1]


def test_fisher_rao_scr384_matched_head_init_and_bn_parity() -> None:
    """All fisher_rao_scr384 heads share identical initial linear weights and identical BN tracking."""
    jobs = fisher_rao_scr384_jobs(smoke=False)
    s91 = {j["id"].split("-fr-scr384-")[-1]: j for j in jobs if j["seed"] == 91}
    h_sem = build_stage2_head(s91["sem_hellinger_tau1"]["head"], 384, 192, seed=91, hidden_dim_override=768)
    h_blk = build_stage2_head(s91["block_l2"]["head"], 384, 192, seed=91, hidden_dim_override=768)
    h_bn = build_stage2_head(s91["bn_mlp"]["head"], 384, 192, seed=91, hidden_dim_override=768)
    for p1, p2, p3 in zip(h_sem.parameters(), h_blk.parameters(), h_bn.parameters(), strict=True):
        assert torch.equal(p1, p2) and torch.equal(p1, p3)

    # Single forward via forward_logits + map_logits increments BN num_batches_tracked exactly once
    x = torch.randn(16, 384)
    h_sem.train()
    h_blk.train()
    _ = h_sem.map_logits(h_sem.forward_logits(x))
    _ = h_blk.map_logits(h_blk.forward_logits(x))
    bn_sem = [m for m in h_sem.modules() if isinstance(m, torch.nn.BatchNorm1d)][0]
    bn_blk = [m for m in h_blk.modules() if isinstance(m, torch.nn.BatchNorm1d)][0]
    assert int(bn_sem.num_batches_tracked.item()) == 1
    assert int(bn_blk.num_batches_tracked.item()) == 1


def test_track_b_production_sampler_and_ema_gradient_routing(tmp_path: Path) -> None:
    """Exercise the real ScreenedTrajectorySampler and verify online/EMA gradient routing."""
    mpath = prepare_screened_boom_manifest(tmp_path, tmp_path, tmp_path / "m", smoke=True)
    sampler = ScreenedTrajectorySampler(mpath, seed=123)
    ctx_n, fut_n, ctx_r, fut_r = sampler.sample_predictive_batch(n_traj=8, n_win=4)
    assert ctx_n.shape == (4, 8, CTX_LEN) and fut_n.shape == (4, 8, FUT_LEN)
    assert np.isfinite(ctx_n).all() and np.isfinite(fut_n).all()

    mv = sampler.sample_multiview_windows(batch_size=16)
    assert mv.shape == (16, CTX_LEN) and np.isfinite(mv).all()
    assert (mv.std(axis=1) > 0.5).all()  # guarantees zero uninitialized/flat rows

    # Verify non-overlapping starts from manifest
    for q in sampler.queries[:4]:
        _, starts = sampler.by_query[q][0]
        picked = sampler._sample_spread_clean_starts(starts, n_win=4)
        assert len(picked) == 4
        assert np.all(np.diff(picked) >= PAIR_LEN)

    # EMA gradient routing: online encoder + projector + predictor all receive grads; EMA gets none
    torch.manual_seed(42)
    online = TimeSeriesViTXS(dim=32, depth=2, num_heads=2, patch_size=8, proj_dim=16, proj_hidden=32)
    ema = copy.deepcopy(online)
    for p in ema.parameters():
        p.requires_grad_(False)
    y_hat = online.forward_features(torch.from_numpy(ctx_n).reshape(32, CTX_LEN))["pred_head"].reshape(4, 8, 16)
    with torch.no_grad():
        y_tgt = ema.forward_features(torch.from_numpy(fut_n).reshape(32, FUT_LEN))["proj"].reshape(4, 8, 16)
    loss = PredPillaiLWLoss(shrink=True, shrink_mode="iid", detach_target=True)(y_hat, y_tgt)
    loss.backward()
    for name, p in online.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0.0, name
    for name, p in ema.named_parameters():
        assert p.grad is None, name
