"""Training and layer-wise compositional evaluation runner for discrete Event SSL."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from benchmarks.common.runtime import (
    assert_no_grad_accum_trap,
    collect_environment_metadata,
    compute_rankme_and_pr,
    seed_everything,
)
from losses import build_loss

from .baselines import extract_bag_of_tuples
from .model import (
    EventEncoderConfig,
    EventTransformer,
    episodes_to_batch_arrays,
    sample_temporal_crop,
)

try:
    from aionoscope_fsm import (
        ARCHETYPES,
        RECOVERY_MODES,
        TIMING_TIERS,
        EventEpisode,
        build_dataset,
    )
except ImportError as exc:
    raise ImportError(
        "aionoscope-fsm is required for the Events benchmark. "
        "Install with: pip install -e . --group events (or: uv sync --group events)"
    ) from exc


def _extract_layer_embeddings(
    model: EventTransformer,
    episodes: list[EventEpisode],
    *,
    device: torch.device,
    batch_size: int = 256,
    layer_indices: tuple[int, ...] = (1, 3, 5),
) -> dict[str, np.ndarray]:
    """Extract per-layer [CLS] and final pooled representations in float32."""
    model.eval()
    arrs = episodes_to_batch_arrays(episodes, max_len=model.cfg.max_len)
    n = len(episodes)
    per_layer: dict[str, list[np.ndarray]] = {f"L{idx + 1}": [] for idx in layer_indices}
    final_list: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            k = torch.from_numpy(arrs["k"][start:end]).to(device)
            dt = torch.from_numpy(arrs["dt"][start:end]).to(device)
            attrs = torch.from_numpy(arrs["attrs"][start:end]).to(device)
            roles = torch.from_numpy(arrs["roles"][start:end]).to(device)
            mask = torch.from_numpy(arrs["mask"][start:end]).to(device)
            cls_layers, pooled = model.forward_layers(k, dt, attrs, roles, mask)
            for idx in layer_indices:
                if idx < len(cls_layers):
                    per_layer[f"L{idx + 1}"].append(cls_layers[idx].float().cpu().numpy())
            final_list.append(pooled.float().cpu().numpy())

    out = {k: np.concatenate(v, axis=0) for k, v in per_layer.items() if v}
    out["final"] = np.concatenate(final_list, axis=0)
    return out


def _fit_and_score_probes(
    x_train: np.ndarray,
    eps_train: list[EventEpisode],
    x_test: np.ndarray,
    eps_test: list[EventEpisode],
    x_comp: np.ndarray,
    eps_comp: list[EventEpisode],
    *,
    seed: int = 42,
) -> dict[str, float]:
    """Fit L2-regularized linear probes on p_align and score core + 30-combo holdout."""
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xte = scaler.transform(x_test)
    xco = scaler.transform(x_comp)

    def _y_arch(eps: list[EventEpisode]) -> np.ndarray:
        return np.array([ARCHETYPES.index(e.state.archetype) for e in eps], dtype=np.int64)

    def _y_timing(eps: list[EventEpisode]) -> np.ndarray:
        return np.array([TIMING_TIERS.index(e.state.timing_tier) for e in eps], dtype=np.int64)

    def _y_recovery(eps: list[EventEpisode]) -> np.ndarray:
        return np.array([RECOVERY_MODES.index(e.state.recovery_mode) for e in eps], dtype=np.int64)

    def _probe(ytr: np.ndarray, yev: np.ndarray, xev: np.ndarray) -> tuple[float, float]:
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        clf.fit(xtr, ytr)
        pred = clf.predict(xev)
        return float(accuracy_score(yev, pred)), float(f1_score(yev, pred, average="macro"))

    core_arch_acc, core_arch_f1 = _probe(_y_arch(eps_train), _y_arch(eps_test), xte)
    comp_arch_acc, comp_arch_f1 = _probe(_y_arch(eps_train), _y_arch(eps_comp), xco)
    comp_timing_acc, comp_timing_f1 = _probe(_y_timing(eps_train), _y_timing(eps_comp), xco)
    comp_rec_acc, comp_rec_f1 = _probe(_y_recovery(eps_train), _y_recovery(eps_comp), xco)

    comp_macro_f1 = (comp_arch_f1 + comp_timing_f1 + comp_rec_f1) / 3.0
    return {
        "core_archetype_acc": core_arch_acc,
        "core_archetype_macro_f1": core_arch_f1,
        "comp_archetype_acc": comp_arch_acc,
        "comp_timing_acc": comp_timing_acc,
        "comp_rare_factor_acc": comp_rec_acc,
        "comp_aggregate_macro_f1": comp_macro_f1,
    }


def _view_retrieval_r10(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Self-oracle R@10 matching View A episodes to their View B observer streams."""
    a = emb_a / np.maximum(np.linalg.norm(emb_a, axis=1, keepdims=True), 1e-8)
    b = emb_b / np.maximum(np.linalg.norm(emb_b, axis=1, keepdims=True), 1e-8)
    sims = a @ b.T
    k = min(10, sims.shape[1])
    topk = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    targets = np.arange(sims.shape[0])[:, None]
    return float((topk == targets).any(axis=1).mean())


def run_event_benchmark(
    *,
    loss_name: str = "mmse_lw",
    loss_kwargs: dict[str, Any] | None = None,
    steps: int = 5000,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    proj_norm: str = "batch",
    use_anchor_proj: bool = False,
    seed: int = 42,
    dataset_seed: int = 42,
    grad_accum_steps: int = 1,
    allow_grad_accum_mismatch: bool = False,
    activation_checkpointing: bool = False,
    use_bf16: bool = True,
    smoke: bool = False,
    run_controls: bool = True,
) -> dict[str, Any]:
    """Run one complete Event-SSL training + layer-wise compositional evaluation."""
    assert_no_grad_accum_trap(grad_accum_steps, allow_mismatch=allow_grad_accum_mismatch)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    if smoke:
        ds = build_dataset(
            seed=dataset_seed,
            n_u_events=96,
            n_u_text=32,
            n_align=60,
            n_val=30,
            n_test_per_arch=4,
            n_cf_per_suite=10,
            n_comp_per_combo=1,
            n_qa=20,
        )
        cfg = EventEncoderConfig(
            d_model=64,
            n_layers=4,
            n_heads=4,
            ffn_dim=128,
            proj_hidden_dim=128,
            proj_out_dim=64,
            proj_norm=proj_norm,
            use_anchor_proj=use_anchor_proj,
            activation_checkpointing=activation_checkpointing,
        )
        steps = min(steps, 12)
        batch_size = min(batch_size, 16)
        layer_indices = (1, 3)
    else:
        ds = build_dataset(seed=dataset_seed)
        cfg = EventEncoderConfig(
            proj_norm=proj_norm,
            use_anchor_proj=use_anchor_proj,
            activation_checkpointing=activation_checkpointing,
        )
        layer_indices = (1, 3, 5)

    results: dict[str, Any] = {
        "suite": "events",
        "loss_name": loss_name,
        "loss_kwargs": dict(loss_kwargs or {}),
        "seed": int(seed),
        "dataset_seed": int(dataset_seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "proj_norm": proj_norm,
        "use_anchor_proj": bool(use_anchor_proj),
        "smoke": bool(smoke),
        "env": collect_environment_metadata(use_bf16=amp_enabled),
    }

    # Optional mandatory controls: bag-of-tuples + untrained random_init
    if run_controls:
        bag_tr = extract_bag_of_tuples(ds.p_align)
        bag_te = extract_bag_of_tuples(ds.p_test_core)
        bag_co = extract_bag_of_tuples(ds.p_test_comp)
        results["control_bag_of_tuples"] = _fit_and_score_probes(
            bag_tr, ds.p_align, bag_te, ds.p_test_core, bag_co, ds.p_test_comp, seed=seed
        )

    model = EventTransformer(cfg).to(device)
    if run_controls:
        rand_tr = _extract_layer_embeddings(model, ds.p_align, device=device, layer_indices=layer_indices)
        rand_te = _extract_layer_embeddings(model, ds.p_test_core, device=device, layer_indices=layer_indices)
        rand_co = _extract_layer_embeddings(model, ds.p_test_comp, device=device, layer_indices=layer_indices)
        results["control_random_init"] = {
            lk: _fit_and_score_probes(
                rand_tr[lk], ds.p_align, rand_te[lk], ds.p_test_core, rand_co[lk], ds.p_test_comp, seed=seed
            )
            for lk in rand_tr
        }

    if loss_name == "random_init":
        return results

    criterion = build_loss(loss_name, **(loss_kwargs or {})).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed + 1000)

    n_train = len(ds.u_events_a)
    clipped_steps = 0
    last_loss = 0.0
    model.train()

    for step in range(1, steps + 1):
        # Cosine LR with 5% linear warmup
        warmup = max(1, int(0.05 * steps))
        if step <= warmup:
            scale = step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * scale

        idx = rng.integers(0, n_train, size=batch_size)
        # Symmetric V=6 multi-observer views: [va, vb, crop(va), crop(va), crop(vb), crop(vb)]
        va_list = [ds.u_events_a[i] for i in idx]
        vb_list = [ds.u_events_b_obs[i] for i in idx]
        all_views_eps = (
            va_list
            + vb_list
            + [sample_temporal_crop(ep, rng) for ep in va_list]
            + [sample_temporal_crop(ep, rng) for ep in va_list]
            + [sample_temporal_crop(ep, rng) for ep in vb_list]
            + [sample_temporal_crop(ep, rng) for ep in vb_list]
        )
        n_views = 6
        arrs = episodes_to_batch_arrays(all_views_eps, max_len=cfg.max_len)
        k_t = torch.from_numpy(arrs["k"]).to(device)
        dt_t = torch.from_numpy(arrs["dt"]).to(device)
        a_t = torch.from_numpy(arrs["attrs"]).to(device)
        r_t = torch.from_numpy(arrs["roles"]).to(device)
        m_t = torch.from_numpy(arrs["mask"]).to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            _, proj = model.forward_projected(k_t, dt_t, a_t, r_t, m_t)
        views = proj.view(n_views, batch_size, cfg.proj_out_dim)
        loss = criterion(views)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if grad_norm > 1.0:
            clipped_steps += 1
        optimizer.step()
        last_loss = float(loss.detach().cpu().item())

    # Evaluate frozen trained encoder across intermediate layers & final layer
    emb_tr = _extract_layer_embeddings(model, ds.p_align, device=device, layer_indices=layer_indices)
    emb_te = _extract_layer_embeddings(model, ds.p_test_core, device=device, layer_indices=layer_indices)
    emb_te_b = _extract_layer_embeddings(
        model, ds.p_test_core_view_b, device=device, layer_indices=layer_indices
    )
    emb_co = _extract_layer_embeddings(model, ds.p_test_comp, device=device, layer_indices=layer_indices)

    layer_metrics = {}
    for lk in emb_tr:
        probes = _fit_and_score_probes(
            emb_tr[lk], ds.p_align, emb_te[lk], ds.p_test_core, emb_co[lk], ds.p_test_comp, seed=seed
        )
        geom = compute_rankme_and_pr(emb_te[lk])
        probes["view_retrieval_r10"] = _view_retrieval_r10(emb_te[lk], emb_te_b[lk])
        probes.update(geom)
        layer_metrics[lk] = probes

    results["training"] = {
        "final_loss": last_loss,
        "clip_rate": clipped_steps / max(1, steps),
    }
    results["layers"] = layer_metrics
    return results
