"""Multi-rank CPU (Gloo) distributed parity tests for MMSELWLoss and LogDetSNRLoss."""

from __future__ import annotations

import datetime
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from losses import LogDetSNRLoss, MMSELWLoss, build_loss
from losses.covariance_snr import _triu_indices, _unpack_sym_upper


def _init_file_store(rank: int, world_size: int, store_path: str, timeout_s: int = 30) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=timeout_s),
    )


def _parity_worker(
    rank: int,
    world_size: int,
    store_path: str,
    loss_name: str,
    shrink: bool,
    b_sizes: list[int],
    n_views: int,
    dim: int,
    mode: str,
) -> None:
    _init_file_store(rank, world_size, store_path)
    try:
        b_glob = sum(b_sizes)
        gen = torch.Generator().manual_seed(1234)
        if mode == "coincident":
            noise = torch.randn(n_views, b_glob, dim, generator=gen, dtype=torch.float64)
            views_glob = noise - noise.mean(dim=0, keepdim=True)
        elif mode == "constant_1_4":
            views_glob = torch.full((n_views, b_glob, dim), 1.4, dtype=torch.float64)
        elif mode == "fp32":
            views_glob = (
                50.0
                + 2.0 * torch.randn(1, b_glob, dim, generator=gen, dtype=torch.float32)
                + torch.randn(n_views, b_glob, dim, generator=gen, dtype=torch.float32)
            )
        elif mode == "bf16":
            views_glob = (
                2.0 * torch.randn(1, b_glob, dim, generator=gen, dtype=torch.bfloat16)
                + torch.randn(n_views, b_glob, dim, generator=gen, dtype=torch.bfloat16)
            )
        else:
            views_glob = (
                1e3
                + 2.0 * torch.randn(1, b_glob, dim, generator=gen, dtype=torch.float64)
                + torch.randn(n_views, b_glob, dim, generator=gen, dtype=torch.float64)
            )

        # Use non-tiny jitter on Woodbury cases so full-row-rank gradients are O(1e-2) rather than O(1e-12).
        is_woodbury = loss_name == "mmse_lw" and (not shrink) and (n_views * b_glob - 1) <= dim
        loss_kwargs = {"shrink": shrink, "chol_floor_rel": 1e-2} if is_woodbury else {"shrink": shrink}

        ref_in = views_glob.clone().requires_grad_()
        ref_loss, ref_metrics = build_loss(loss_name, sync_dist=False, **loss_kwargs)(
            ref_in, return_metrics=True
        )
        ref_grad = torch.autograd.grad(ref_loss, ref_in)[0]

        start = sum(b_sizes[:rank])
        end = start + b_sizes[rank]
        loc_in = views_glob[:, start:end, :].clone().requires_grad_()
        dist_loss, dist_metrics = build_loss(loss_name, sync_dist=True, **loss_kwargs)(
            loc_in, return_metrics=True
        )
        dist_grad = torch.autograd.grad(dist_loss, loc_in)[0]

        if mode == "constant_1_4":
            expected_val = 1.0 if loss_name == "mmse_lw" else 0.0
            assert ref_loss.item() == expected_val
            assert ref_grad.norm().item() == 0.0
            assert dist_loss.item() == expected_val
            assert dist_grad.norm().item() == 0.0
        elif mode in ("fp32", "bf16"):
            torch.testing.assert_close(dist_loss, ref_loss, atol=1e-5, rtol=1e-5)
            expected_loc_grad = ref_grad[:, start:end, :] * float(world_size)
            tol = 1e-2 if mode == "bf16" else 1e-5
            assert expected_loc_grad.norm().item() > 1e-4
            torch.testing.assert_close(dist_grad, expected_loc_grad, atol=tol, rtol=tol)
        else:
            torch.testing.assert_close(dist_loss, ref_loss, atol=1e-6, rtol=1e-6)
            for key in ("mu_w", "alpha_lw", "chol_retry_count"):
                torch.testing.assert_close(dist_metrics[key], ref_metrics[key], atol=1e-6, rtol=1e-6)
            expected_loc_grad = ref_grad[:, start:end, :] * float(world_size)
            if is_woodbury:
                assert expected_loc_grad.norm().item() > 1e-4
            torch.testing.assert_close(dist_grad, expected_loc_grad, atol=1e-9, rtol=1e-8)
    finally:
        dist.destroy_process_group()


def _ill_conditioned_mmse_worker(rank: int, world_size: int, store_path: str) -> None:
    """Verify distributed MMSELWLoss preserves single-Cholesky ill-conditioned regressions for B_glob > D."""
    _init_file_store(rank, world_size, store_path)
    try:
        # 1. Near-null residual derivative (t = 2^-20, B_glob = 4 > D = 2, split [2, 2]).
        y = torch.tensor([1.0, 6.0], dtype=torch.float64)
        u = torch.tensor([-6.0, 1.0], dtype=torch.float64)
        s = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        t = torch.tensor(2.0**-20, dtype=torch.float64, requires_grad=True)
        centers = torch.stack([y, -y, y, -y])
        residuals = y.unsqueeze(0) + (s * t).unsqueeze(1) * u.unsqueeze(0)
        full = torch.stack([centers + residuals, centers - residuals])
        loc = full[:, 2 * rank : 2 * (rank + 1), :]
        loss = MMSELWLoss(sync_dist=True)(loc)
        dldt = torch.autograd.grad(loss, t)[0].item()
        assert abs(dldt) < 1e-12

        # 2. Small-noise rank-1 signal counterexample (a = 2^-24, B_glob = 4 > D = 2, split [2, 2]).
        a = 2.0**-24
        c_mat = torch.tensor([[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0], [0.0, 0.0]], dtype=torch.float64)
        e_mat = torch.tensor([[0.0, 0.0], [a, 0.0], [0.0, 0.0], [0.0, a]], dtype=torch.float64)
        v_full = torch.stack([c_mat + e_mat, c_mat - e_mat])
        v_loc = v_full[:, 2 * rank : 2 * (rank + 1), :].clone().requires_grad_()
        loss2 = MMSELWLoss(sync_dist=True)(v_loc)
        assert loss2.item() == pytest.approx(0.5, abs=1e-6)

        # 3. Singular Sigma_W + full-rank T (shrink=False, chol_floor_rel=0.0, B_glob=4 > D=2):
        # Single-Cholesky MMSE-LW factors T only, so chol_retry_count must stay 0.
        g = torch.Generator().manual_seed(5)
        c3 = torch.randn(4, 2, generator=g, dtype=torch.float64)
        r3 = torch.zeros(4, 2, dtype=torch.float64)
        r3[:, 0] = torch.randn(4, generator=g, dtype=torch.float64)
        v3 = torch.stack([c3 + r3, c3 - r3])
        v3_loc = v3[:, 2 * rank : 2 * (rank + 1), :].clone().requires_grad_()
        l3, m3 = MMSELWLoss(shrink=False, chol_floor_rel=0.0, sync_dist=True)(v3_loc, return_metrics=True)
        assert m3["chol_retry_count"].item() == 0.0
        assert torch.isfinite(torch.autograd.grad(l3, v3_loc)[0]).all()
    finally:
        dist.destroy_process_group()


def _inference_then_train_worker(rank: int, world_size: int, store_path: str) -> None:
    """Running under torch.inference_mode() first must not poison subsequent training backward."""
    _init_file_store(rank, world_size, store_path)
    try:
        gen = torch.Generator().manual_seed(11 + rank)
        v_eval = torch.randn(3, 4, 6, generator=gen)
        for cls in (MMSELWLoss, LogDetSNRLoss):
            crit = cls(sync_dist=True)
            with torch.inference_mode():
                loss_eval = crit(v_eval)
                assert torch.isfinite(loss_eval)
            with torch.no_grad():
                loss_ng = crit(v_eval)
                assert torch.isfinite(loss_ng)
            v_train = torch.randn(3, 4, 6, generator=gen, requires_grad=True)
            loss_train = crit(v_train)
            loss_train.backward()
            assert v_train.grad is not None and torch.isfinite(v_train.grad).all()
    finally:
        dist.destroy_process_group()


def _once_differentiable_worker(rank: int, world_size: int, store_path: str) -> None:
    """Higher-order differentiation (create_graph=True) must raise under sync_dist=True."""
    _init_file_store(rank, world_size, store_path)
    try:
        gen = torch.Generator().manual_seed(31 + rank)
        for cls in (MMSELWLoss, LogDetSNRLoss):
            v = torch.randn(3, 3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
            loss = cls(sync_dist=True)(v)
            with pytest.raises(RuntimeError, match="create_graph=True"):
                torch.autograd.grad(loss, v, create_graph=True)
    finally:
        dist.destroy_process_group()


def _subgroup_worker(rank: int, world_size: int, store_path: str) -> None:
    """Verify non-default process_group subgroups (ranks [1, 2] unequal batches), singleton, and non-member error."""
    _init_file_store(rank, world_size, store_path)
    try:
        sub_12 = dist.new_group(ranks=[1, 2])
        sub_0 = dist.new_group(ranks=[0])

        # Non-member check: rank 0 is not in sub_12.
        if rank == 0:
            v0 = torch.randn(3, 3, 5)
            with pytest.raises(ValueError, match="not a member"):
                MMSELWLoss(sync_dist=True, process_group=sub_12)(v0)
            # Singleton subgroup falls back cleanly to single-process execution.
            v0_req = v0.clone().requires_grad_()
            l_single = MMSELWLoss(sync_dist=False)(v0_req)
            l_sub0 = MMSELWLoss(sync_dist=True, process_group=sub_0)(v0_req)
            assert torch.equal(l_single, l_sub0)

        if rank in (1, 2):
            b_sizes = [1, 4]
            b_glob = sum(b_sizes)
            gen = torch.Generator().manual_seed(55)
            x_glob = (
                25.0
                + 1.5 * torch.randn(1, b_glob, 6, generator=gen)
                + torch.randn(3, b_glob, 6, generator=gen)
            )
            local_idx = 0 if rank == 1 else 1
            start = sum(b_sizes[:local_idx])
            end = start + b_sizes[local_idx]
            for loss_name, out_dim in (("mmse_lw", 8), ("logdet_snr", 5)):
                torch.manual_seed(88)
                ref_model = nn.Linear(6, out_dim)
                ref_loss = build_loss(loss_name, sync_dist=False)(ref_model(x_glob))
                ref_loss.backward()

                torch.manual_seed(88)
                ddp_model = DDP(nn.Linear(6, out_dim), process_group=sub_12)
                dist_loss = build_loss(loss_name, sync_dist=True, process_group=sub_12)(
                    ddp_model(x_glob[:, start:end, :])
                )
                dist_loss.backward()

                torch.testing.assert_close(dist_loss.detach(), ref_loss.detach(), atol=1e-6, rtol=1e-5)
                for p_ddp, p_ref in zip(ddp_model.module.parameters(), ref_model.parameters(), strict=True):
                    assert p_ddp.grad is not None and p_ref.grad is not None
                    torch.testing.assert_close(p_ddp.grad, p_ref.grad, atol=1e-5, rtol=1e-4)
    finally:
        dist.destroy_process_group()


def _ddp_model_worker(
    rank: int,
    world_size: int,
    store_path: str,
    loss_name: str,
    b_sizes: list[int],
    n_views: int,
    in_dim: int,
    out_dim: int,
) -> None:
    _init_file_store(rank, world_size, store_path)
    try:
        b_glob = sum(b_sizes)
        gen = torch.Generator().manual_seed(77)
        x_glob = (
            100.0
            + 1.5 * torch.randn(1, b_glob, in_dim, generator=gen)
            + torch.randn(n_views, b_glob, in_dim, generator=gen)
        )

        torch.manual_seed(99)
        ref_model = nn.Linear(in_dim, out_dim)
        ref_loss = build_loss(loss_name, sync_dist=False)(ref_model(x_glob))
        ref_loss.backward()

        torch.manual_seed(99)
        ddp_model = DDP(nn.Linear(in_dim, out_dim))
        start = sum(b_sizes[:rank])
        end = start + b_sizes[rank]
        dist_loss = build_loss(loss_name, sync_dist=True)(ddp_model(x_glob[:, start:end, :]))
        dist_loss.backward()

        torch.testing.assert_close(dist_loss.detach(), ref_loss.detach(), atol=1e-6, rtol=1e-5)
        for p_ddp, p_ref in zip(ddp_model.module.parameters(), ref_model.parameters(), strict=True):
            assert p_ddp.grad is not None and p_ref.grad is not None
            torch.testing.assert_close(p_ddp.grad, p_ref.grad, atol=1e-5, rtol=1e-4)
    finally:
        dist.destroy_process_group()


def _error_worker(rank: int, world_size: int, store_path: str, mode: str) -> None:
    _init_file_store(rank, world_size, store_path, timeout_s=15)
    try:
        if mode == "mismatch_dim":
            views = torch.randn(2, 3, 4 if rank == 0 else 6)
            pattern = r"matching \(V, D\)"
            shrink = True
        elif mode == "mismatch_views":
            views = torch.randn(2 if rank == 0 else 3, 3, 4)
            pattern = r"matching \(V, D\)"
            shrink = True
        elif mode == "mismatch_shrink":
            views = torch.randn(2, 3, 4)
            pattern = r"matching shrink"
            shrink = rank == 0
        else:
            # Asymmetric invalid local batch (B_loc == 0 on rank 0, valid on rank 1) must raise on both ranks.
            views = torch.randn(2, 0 if rank == 0 else 3, 4)
            pattern = r"B_loc >= 1"
            shrink = True
        with pytest.raises(ValueError, match=pattern):
            MMSELWLoss(shrink=shrink, sync_dist=True)(views)
    finally:
        dist.destroy_process_group()


def test_sync_dist_noop_without_process_group() -> None:
    gen = torch.Generator().manual_seed(0)
    views = 2.0 * torch.randn(1, 6, 8, generator=gen) + torch.randn(3, 6, 8, generator=gen)
    for cls in (MMSELWLoss, LogDetSNRLoss):
        v1, v2 = views.clone().requires_grad_(), views.clone().requires_grad_()
        l1, m1 = cls(sync_dist=False)(v1, return_metrics=True)
        l2, m2 = cls(sync_dist=True)(v2, return_metrics=True)
        g1 = torch.autograd.grad(l1, v1)[0]
        g2 = torch.autograd.grad(l2, v2)[0]
        assert torch.equal(l1, l2)
        assert torch.equal(g1, g2)
        for k in m1:
            assert torch.equal(m1[k], m2[k])


def test_symmetric_packing_gradcheck() -> None:
    gen = torch.Generator().manual_seed(3)
    x = torch.randn(5, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    row_idx, col_idx = _triu_indices(4, x.device)

    def fn(inp: torch.Tensor) -> torch.Tensor:
        mat = inp.T @ inp
        mat = 0.5 * (mat + mat.T)
        packed = mat[row_idx, col_idx]
        unpacked = _unpack_sym_upper(packed, 4, row_idx, col_idx)
        return (unpacked * torch.arange(1, 17, dtype=torch.float64).reshape(4, 4)).sum()

    assert torch.autograd.gradcheck(fn, (x,))


@pytest.mark.parametrize(
    ("loss_name", "shrink", "b_sizes", "n_views", "dim", "mode"),
    [
        # MMSE-LW (B_glob <= D and B_glob == D): equal, unequal with B_loc=1, 3-rank, unshrunk, coincident
        ("mmse_lw", True, [3, 3], 4, 10, "normal"),
        ("mmse_lw", True, [1, 5], 4, 10, "normal"),
        ("mmse_lw", True, [3, 3], 4, 6, "normal"),  # B_glob == D
        ("mmse_lw", True, [1, 2, 3], 3, 8, "normal"),
        ("mmse_lw", False, [2, 4], 4, 8, "normal"),
        ("mmse_lw", True, [2, 3], 3, 8, "coincident"),
        # MMSE-LW unshrunk Woodbury (V * B_glob - 1 <= D, including boundary == D and fp32/bf16)
        ("mmse_lw", False, [1, 3], 2, 10, "normal"),
        ("mmse_lw", False, [2, 2], 2, 7, "fp32"),  # V * B_glob - 1 == D
        ("mmse_lw", False, [1, 3], 2, 10, "bf16"),
        # MMSE-LW (B_glob > D): equal, unequal with B_loc=1, 3-rank, unshrunk, D=1, constant 1.4, fp32
        ("mmse_lw", True, [6, 6], 3, 5, "normal"),
        ("mmse_lw", True, [1, 8], 3, 5, "normal"),
        ("mmse_lw", True, [2, 3, 5], 3, 6, "normal"),
        ("mmse_lw", False, [5, 7], 3, 5, "normal"),
        ("mmse_lw", True, [4, 5], 3, 5, "coincident"),
        ("mmse_lw", True, [1, 3], 2, 1, "constant_1_4"),
        ("mmse_lw", True, [1, 2], 2, 1, "constant_1_4"),  # odd B_glob=3 single-process & dist check
        ("mmse_lw", True, [2, 32], 8, 1, "constant_1_4"),  # V=8 SIMD reduction mismatch regression
        ("mmse_lw", True, [3, 4], 3, 5, "fp32"),
        # Log-Det SNR packed Chan: B_glob <= D, B_glob > D, D=1, constant 1.4 collapse, unequal B_loc=1
        ("logdet_snr", True, [1, 5], 4, 10, "normal"),
        ("logdet_snr", True, [4, 7], 3, 5, "normal"),
        ("logdet_snr", False, [5, 7], 3, 5, "normal"),
        ("logdet_snr", True, [1, 3], 2, 1, "constant_1_4"),
        ("logdet_snr", True, [2, 32], 8, 1, "constant_1_4"),  # V=8 SIMD reduction mismatch regression
        ("logdet_snr", True, [1, 2], 3, 1, "normal"),
    ],
)
def test_distributed_covariance_matches_single_process(
    loss_name: str,
    shrink: bool,
    b_sizes: list[int],
    n_views: int,
    dim: int,
    mode: str,
) -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = str(Path(tmpdir) / "store")
        mp.spawn(
            _parity_worker,
            args=(len(b_sizes), store_path, loss_name, shrink, b_sizes, n_views, dim, mode),
            nprocs=len(b_sizes),
            join=True,
        )


def test_distributed_mmse_ill_conditioned_regressions() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_ill_conditioned_mmse_worker, args=(2, str(Path(tmpdir) / "store")), nprocs=2, join=True)


def test_distributed_inference_mode_then_training() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_inference_then_train_worker, args=(2, str(Path(tmpdir) / "store")), nprocs=2, join=True)


def test_distributed_once_differentiable_rejects_double_backward() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_once_differentiable_worker, args=(2, str(Path(tmpdir) / "store")), nprocs=2, join=True)


def test_distributed_subgroup_singleton_and_non_member() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(_subgroup_worker, args=(3, str(Path(tmpdir) / "store")), nprocs=3, join=True)


@pytest.mark.parametrize(
    ("loss_name", "b_sizes", "out_dim"),
    [
        ("mmse_lw", [3, 3], 10),
        ("mmse_lw", [1, 5], 10),
        ("mmse_lw", [1, 7], 5),
        ("logdet_snr", [1, 5], 8),
    ],
)
def test_distributed_ddp_parameter_grads_match_single_process(
    loss_name: str, b_sizes: list[int], out_dim: int
) -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = str(Path(tmpdir) / "store")
        mp.spawn(
            _ddp_model_worker,
            args=(len(b_sizes), store_path, loss_name, b_sizes, 3, 6, out_dim),
            nprocs=len(b_sizes),
            join=True,
        )


@pytest.mark.parametrize("mode", ["mismatch_dim", "mismatch_views", "mismatch_shrink", "empty_rank"])
def test_distributed_validation_errors_coordinated(mode: str) -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed is not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = str(Path(tmpdir) / "store")
        mp.spawn(_error_worker, args=(2, store_path, mode), nprocs=2, join=True)
