"""Family 1 — Covariance SNR anti-collapse losses (fp64 Cholesky core).

Implements:
  - ``MMSELWLoss``   [Our formulation]: Bounded Pillai-trace noise-fraction SNR
    with object-clustered Ledoit-Wolf shrinkage on the within-view covariance.
  - ``LogDetSNRLoss`` [Our formulation]: Normalized log Wilks' Lambda SNR with
    the same object-clustered Ledoit-Wolf shrinkage.

Classical & literature lineage:
  - Pillai (1955), MANOVA trace; Wilks (1932), Wilks' Lambda
  - Ledoit & Wolf (2004), well-conditioned linear covariance shrinkage
  - Dorfer, Kelz & Widmer (ICLR 2016), DeepLDA
  - Ermolov et al. (2021), W-MSE (arXiv:2007.06346)
  - Ozsoy et al. (2022), CorInfoMax (arXiv:2209.07999)
  - Wu et al. (2026), Fisher Contrastive Learning (arXiv:2610.40162)

Precision & performance notes:
  - Runs strictly in ``float64`` with AMP autocast and ``torch.compile`` disabled
    for numerical stability of the ``D x D`` Cholesky factorizations.
  - Complexity: ``O(B V D^2 + B V^2 D + D^3)``. Keep projector width ``D <= 512``
    for fast steps (for ``D >= 1024``, prefer ``CCPRLoss`` or sliced objectives).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ._common import autocast_device_type, compiler_disable, validate_views


def _build_helmert_matrix(n: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build the (n, n-1) Helmert basis Q for n >= 1.

    Column k-1 contrasts the first k rows with row k (zero-based). Over the
    reals, Q.T @ Q = I and Q @ Q.T projects away the mean. Thus Q.T @ Z
    has the same feature Gram as Z - Z.mean(0), up to numerical roundoff.
    """
    q = torch.zeros((n, n - 1), device=device, dtype=dtype)
    for j in range(n - 1):
        k = j + 1
        denom = math.sqrt(float(k * (k + 1)))
        q[:k, j] = 1.0 / denom
        q[k, j] = -float(k) / denom
    return q


def _cluster_lw_covariances(
    views: torch.Tensor,
    *,
    shrink: bool,
    chol_floor_abs: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return shrunk noise before jitter, centered centroids C, S_B, jitter scale, and metrics.

    With W_b the per-object scatter and W its mean, the Gram shortcut computes
    sum_b ||W_b - W||_F² / (B (B - 1)). The denominator for shrinkage is
    ||W - mu_w I||_F². Degenerate estimates use full shrinkage when enabled.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(dtype=torch.float64)
    z_bar = z64.mean(dim=0)  # (B, D)
    z_grand = z_bar.mean(dim=0, keepdim=True)  # (1, D)

    e_vbd = z64 - z_bar.unsqueeze(0)  # (V, B, D)
    e_bvd = e_vbd.transpose(0, 1).contiguous()  # (B, V, D)
    e_flat = e_bvd.reshape(bsz * n_views, dim)  # (B*V, D)

    n_dof = float(bsz * (n_views - 1))
    sigma_w = (e_flat.T @ e_flat) / n_dof
    sigma_w = 0.5 * (sigma_w + sigma_w.T)

    c_bd = z_bar - z_grand  # (B, D)
    s_b = (c_bd.T @ c_bd) / float(bsz)
    s_b = 0.5 * (s_b + s_b.T)

    # Keep gradients through the shrinkage target and the relative jitter.
    mu_w = torch.diagonal(sigma_w).mean()

    if shrink:
        mu_det = mu_w.detach()
        w_frob_sq = sigma_w.detach().square().sum()
        delta_sq = (w_frob_sq - float(dim) * mu_det.square()).clamp_min(0.0)

        # Exact O(B V^2 D) object-cluster dispersion via per-object Gram matrices
        e_det = e_bvd.detach()
        gram_b = torch.bmm(e_det, e_det.transpose(1, 2))  # (B, V, V)
        mean_wb_frob_sq = (gram_b * gram_b).sum(dim=(1, 2)).mean() / float((n_views - 1) ** 2)
        pi_cluster = (mean_wb_frob_sq - w_frob_sq).clamp_min(0.0) / float(bsz - 1)

        delta_tol = (1e-24 * float(dim) * mu_det.square()).clamp_min(1e-60)
        deg_mask = (delta_sq <= delta_tol) | (mu_det <= chol_floor_abs)
        alpha_lw = torch.where(
            deg_mask,
            torch.ones((), device=z64.device, dtype=torch.float64),
            (pi_cluster / delta_sq.clamp_min(1e-60)).clamp(0.0, 1.0),
        )
    else:
        alpha_lw = torch.zeros((), device=z64.device, dtype=torch.float64)

    eye_d = torch.eye(dim, device=z64.device, dtype=torch.float64)
    sigma_w_base = (1.0 - alpha_lw) * sigma_w + alpha_lw * mu_w * eye_d
    eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))
    return sigma_w_base, c_bd, s_b, eps_scale, {
        "mu_w": mu_w.detach().to(dtype=torch.float32),
        "alpha_lw": alpha_lw.detach().to(dtype=torch.float32),
    }


def _cluster_lw_anova_cholesky(
    views: torch.Tensor,
    *,
    factor_noise: bool = True,
    shrink: bool = True,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Factor total T = N + S_B under the shared jitter schedule.

    Returns ``(noise_or_lw, c_bd, s_b, l_t, metrics)``. With ``factor_noise=True``
    the first entry is the differentiable Cholesky factor ``L_W`` (for Log-Det SNR).
    Otherwise it is regularized ``N`` itself and ``L_T`` is detached because MMSE-LW
    uses a closed-form backward.
    """
    sigma_w_base, c_bd, s_b, eps_scale, metrics = _cluster_lw_covariances(
        views, shrink=shrink, chol_floor_abs=chol_floor_abs
    )
    eye_d = torch.eye(s_b.shape[0], device=s_b.device, dtype=s_b.dtype)
    jitter_rel = float(chol_floor_rel)
    n_tries = int(max_chol_retries) + 1

    for attempt in range(n_tries + 1):
        last = attempt == n_tries
        eps = 1e-4 * eps_scale + 1e-6 if last else jitter_rel * eps_scale
        noise = sigma_w_base + eps * eye_d
        total = noise + s_b
        # The last fallback raises if the matrix still cannot be factored.
        l_t, info = torch.linalg.cholesky_ex(total if factor_noise else total.detach(), check_errors=last)
        failed = info != 0
        if factor_noise:
            noise, info_w = torch.linalg.cholesky_ex(noise, check_errors=last)
            failed = failed | (info_w != 0)
        if not bool(failed.item()):
            break
        jitter_rel *= 10.0

    metrics["chol_retry_count"] = torch.tensor(float(attempt), device=s_b.device, dtype=torch.float32)
    return noise, c_bd, s_b, l_t, metrics


def _sym_cholesky(mat: torch.Tensor) -> torch.Tensor:
    return torch.linalg.cholesky(0.5 * (mat + mat.mT))


def _congruence_upper(l_t: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
    """Compute ``L_T^{-T} inner L_T^{-1}`` via two upper-triangular solves."""
    half = torch.linalg.solve_triangular(l_t.mT, inner, upper=True)
    return torch.linalg.solve_triangular(l_t.mT, half.mT, upper=True)


def _congruence_lower(l_t: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
    """Compute ``L_T^{-1} inner L_T^{-T}`` via two lower-triangular solves."""
    half = torch.linalg.solve_triangular(l_t, inner, upper=False)
    return torch.linalg.solve_triangular(l_t, half.mT, upper=False)


class _NoiseFraction(torch.autograd.Function):
    """tr(T^-1 N) / D for T = N + (C^T C)/B = L_T L_T^T with one Cholesky factor.

    Forward evaluates the Pillai identity ``1 - ||L_T^-1 C^T||_F^2 / (B D)``
    (exact ``1.0`` when ``C = 0`` even for ill-conditioned ``N``), falling back
    to the symmetric PSD trace ``tr(L_T^-1 N L_T^-T) / D`` only when the centered
    rank floor ``1 - (B - 1) / D`` is below ``2e-3`` (or ``B > D``) and the Pillai
    value drops below ``1e-3``.

    Closed-form backward uses the un-squared centroid factor ``U = T^-1 C^T``:
      - ``dL/dN = (U U^T) / (B D)`` (avoids ``I - F`` cancellation and roundoff
        amplification from squared ``S_B``),
      - ``dL/dC = -(2 / (B D)) (T^-1 N U)^T`` for ``B <= D`` (``O(B D^2)``, no
        ``D x D`` factorization in first-order backward) or
        ``(2 / B) C (-L_T^-T (L_T^-1 N L_T^-T) L_T^-1 / D)`` for ``B > D``.
    Under ``create_graph=True``, ``L_T`` is refactored differentiably from the
    symmetrized total covariance. Note: ``setup_context`` and ``jvp`` are not
    implemented, so ``torch.func`` transforms and forward-mode AD are unsupported
    on this path (reverse-mode and reverse-over-reverse are supported).
    """

    @staticmethod
    def forward(ctx, noise: torch.Tensor, c_bd: torch.Tensor, l_t: torch.Tensor) -> torch.Tensor:
        bsz, dim = c_bd.shape
        y_db = torch.linalg.solve_triangular(l_t, c_bd.mT, upper=False)
        pillai = 1.0 - (y_db * y_db).sum() / float(bsz * dim)
        # Skip the host sync whenever the rank floor 1 - (B - 1) / D exceeds 2e-3.
        can_be_tiny = (bsz > dim) or (float(dim - (bsz - 1)) < 2e-3 * float(dim))
        if can_be_tiny and pillai.item() < 1e-3:
            loss = _congruence_lower(l_t, noise).trace() / float(dim)
        else:
            loss = pillai
        ctx.save_for_backward(noise, c_bd, l_t, y_db)
        return loss

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        noise, c_bd, l_t, y_db = ctx.saved_tensors
        bsz, dim = c_bd.shape
        denom = float(bsz * dim)
        if torch.is_grad_enabled():
            s_b = (c_bd.mT @ c_bd) / float(bsz)
            s_b = 0.5 * (s_b + s_b.mT)
            l_t_diff = _sym_cholesky(noise + s_b)
            u_db = torch.cholesky_solve(c_bd.mT, l_t_diff, upper=False)
            grad_n = (u_db @ u_db.mT) / denom
            if bsz <= dim:
                w_db = torch.cholesky_solve(noise @ u_db, l_t_diff, upper=False)
                grad_c = (-2.0 / denom) * w_db.mT
            else:
                grad_sb = -_congruence_upper(l_t_diff, _congruence_lower(l_t_diff, noise)) / float(dim)
                grad_c = (2.0 / float(bsz)) * (c_bd @ grad_sb)
        else:
            u_db = torch.linalg.solve_triangular(l_t.mT, y_db, upper=True)
            grad_n = (u_db @ u_db.mT) / denom
            if bsz <= dim:
                w_db = torch.cholesky_solve(noise @ u_db, l_t, upper=False)
                grad_c = (-2.0 / denom) * w_db.mT
            else:
                grad_sb = -_congruence_upper(l_t, _congruence_lower(l_t, noise)) / float(dim)
                grad_c = (2.0 / float(bsz)) * (c_bd @ grad_sb)
        return grad * grad_n, grad * grad_c, None


def _unshrunk_mmse_woodbury(
    views: torch.Tensor,
    *,
    chol_floor_rel: float = 1e-12,
    chol_floor_abs: float = 1e-30,
    max_chol_retries: int = 8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unshrunk MMSE in the Helmert contrast basis when ``B * V - 1 <= D``.

    For positive jitter eps and b = B - 1 between-object rows, the correction
    to 1 - b/D is eps/D times the trailing b-by-b trace of (R R^T + eps I)^-1.
    This is positive before rounding at any rank. Full row rank of R makes it
    vanish as eps tends to zero. Dependent rows can leave a nonzero correction.
    """
    n_views, bsz, dim = views.shape
    z64 = views.to(dtype=torch.float64)
    q_v = _build_helmert_matrix(n_views, device=z64.device, dtype=torch.float64)
    q_b = _build_helmert_matrix(bsz, device=z64.device, dtype=torch.float64)

    n_w = bsz * (n_views - 1)
    n_b = bsz - 1
    u_w = torch.einsum("vk,vbd->bkd", q_v, z64).reshape(n_w, dim) / math.sqrt(float(n_w))
    z_bar = z64.mean(dim=0)
    u_b = (q_b.T @ z_bar) / math.sqrt(float(bsz))

    mu_w = (u_w * u_w).sum() / float(dim)
    eps_scale = torch.clamp(mu_w, min=float(chol_floor_abs))
    eps = float(chol_floor_rel) * eps_scale

    r_mat = torch.cat([u_w, u_b], dim=0)  # (BV - 1, D)
    n_rows = n_w + n_b
    gram = r_mat @ r_mat.T
    gram = 0.5 * (gram + gram.T)
    eye_n = torch.eye(n_rows, device=z64.device, dtype=torch.float64)

    l_g, info_g = torch.linalg.cholesky_ex(gram + eps * eye_n)
    retry_count = 0
    if int(info_g.item()) != 0:
        jitter = float(chol_floor_rel) * 10.0
        for attempt in range(1, int(max_chol_retries) + 1):
            l_g, info_g = torch.linalg.cholesky_ex(gram + (jitter * eps_scale) * eye_n)
            if int(info_g.item()) == 0:
                retry_count = attempt
                eps = jitter * eps_scale
                break
            jitter *= 10.0
        if int(info_g.item()) != 0:
            eps = 1e-4 * eps_scale + 1e-6
            l_g = torch.linalg.cholesky(gram + eps * eye_n)
            retry_count = int(max_chol_retries) + 1

    e_b_sel = eye_n[:, n_w:]
    sol_b = torch.linalg.solve_triangular(l_g, e_b_sel, upper=False)
    tr_bb = (sol_b * sol_b).sum()
    loss64 = 1.0 - float(n_b) / float(dim) + (eps / float(dim)) * tr_bb

    metrics = {
        "mu_w": mu_w.detach().to(dtype=torch.float32),
        "alpha_lw": torch.zeros((), device=z64.device, dtype=torch.float32),
        "chol_retry_count": torch.tensor(float(retry_count), device=z64.device, dtype=torch.float32),
    }
    return loss64.to(dtype=torch.float32), metrics


class MMSELWLoss(nn.Module):
    """MMSE-LW: Zero-sweep covariance-SNR loss (Pillai's trace + cluster Ledoit-Wolf shrinkage).

    Provenance: ``[Our formulation]`` combining classical MANOVA Pillai's trace
    (Pillai 1955; DeepLDA, Dorfer et al. ICLR 2016) with object-clustered
    Ledoit-Wolf (2004) shrinkage on the within-view covariance ``Sigma_W`` only.

    Minimizes the bounded noise-to-total-variance fraction across dimensions:
      ``L = (1 / D) * tr((Sigma_W_tilde + S_B)^{-1} Sigma_W_tilde) in (0, 1]``
    with no balance weight ``lambda``. Both covariance ratios are scale invariant
    when noise and total scale together. Absolute floors can break this.
    MMSE is at least 1 - rank(S_B) / D, with rank(S_B) <= B - 1 even with shrinkage.
    Identical centroids give MMSE 1, Log-Det SNR 0 and zero first derivatives
    on a smooth branch with inactive log clamps.
    Positive alpha_lw * mu_w makes the noise positive definite even without jitter.

    What we changed & why (hyperparameters removed):
      - Replaced additive invariance + covariance penalties (which need a balance
        weight ``lambda``) with a single dimensionless SNR ratio in ``(0, 1]`` so
        easy high-SNR directions saturate naturally without tuning ``lambda``.
      - Added analytical object-clustered Ledoit-Wolf-style shrinkage on ``Sigma_W``
        only (detached ``alpha_lw``, differentiable ``mu_w``) to eliminate tuning a
        statistical ridge penalty. Keep jitter since ``shrink=True`` still allows
        zero alpha_lw (identical anisotropic scatters) or zero mu_w (duplicate views).

    Recommended default for:
      - Pretrained / warm-start encoders, tokenized text, ``LayerNorm`` projectors,
        and small batches (``B <= 32``) whenever projector width ``D <= 512``.
    """

    def __init__(
        self,
        *,
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
    ) -> None:
        super().__init__()
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute MMSE-LW loss on projected views ``(V, B, D)``."""
        n_views, bsz, dim = validate_views(views)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            if (not self.shrink) and (n_views * bsz - 1) <= dim:
                loss, metrics = _unshrunk_mmse_woodbury(
                    views,
                    chol_floor_rel=self.chol_floor_rel,
                    chol_floor_abs=self.chol_floor_abs,
                    max_chol_retries=self.max_chol_retries,
                )
                return (loss, metrics) if return_metrics else loss

            noise, c_bd, _, l_t, metrics = _cluster_lw_anova_cholesky(
                views,
                factor_noise=False,
                shrink=self.shrink,
                chol_floor_rel=self.chol_floor_rel,
                chol_floor_abs=self.chol_floor_abs,
                max_chol_retries=self.max_chol_retries,
            )
            loss = _NoiseFraction.apply(noise, c_bd, l_t).to(dtype=torch.float32)

        return (loss, metrics) if return_metrics else loss


class LogDetSNRLoss(nn.Module):
    """Log-Det SNR: Zero-sweep normalized log Wilks' Lambda + cluster Ledoit-Wolf shrinkage.

    Provenance: ``[Our formulation]`` combining classical Wilks' Lambda (Wilks 1932;
    related to W-MSE ``arXiv:2007.06346`` and CorInfoMax ``arXiv:2209.07999``) with
    object-clustered Ledoit-Wolf shrinkage on ``Sigma_W``.

    Minimizes:
      ``L = mean_i(log(max(L_W[ii], c)) - log(max(L_T[ii], c)))``
    with c = 1e-30. When the clamp is inactive this equals
    ``-log(det(T) / det(N)) / (2 D)`` for regularized noise N and total T.
    Without shrinkage, let k be the rank gained by adding S_B to Sigma_W.
    As jitter eps tends to zero, the ideal log ratio has leading term
    k * log(eps) / (2 D) plus a finite remainder, even at deficient rank.
    With shrinkage and identical views per object, the same formula holds for
    k = rank(S_B) since alpha_lw = 1 but mu_w = 0. Fixed jitter and the log
    clamp limit what is observable in PyTorch.
    It continues rewarding high-SNR directions logarithmically (unlike bounded
    ``MMSELWLoss``). Pairs especially well with train-fitted z-scoring or 2-crop
    augmentation-noise whitening for frozen k-NN readouts; watch gradient clipping
    on from-scratch image training.

    What we changed & why (hyperparameters removed):
      - Replaced additive invariance + log-det weights and a tuned statistical
        ridge penalty (as in CorInfoMax; related to W-MSE whitening) with a single
        dimensionless log-ratio + analytical object-clustered Ledoit-Wolf-style
        shrinkage on ``Sigma_W`` (retaining numerical Cholesky safeguards).
    """

    def __init__(
        self,
        *,
        shrink: bool = True,
        chol_floor_rel: float = 1e-12,
        chol_floor_abs: float = 1e-30,
        max_chol_retries: int = 8,
    ) -> None:
        super().__init__()
        self.shrink = bool(shrink)
        self.chol_floor_rel = float(chol_floor_rel)
        self.chol_floor_abs = float(chol_floor_abs)
        self.max_chol_retries = int(max_chol_retries)

    @compiler_disable
    def forward(
        self,
        views: torch.Tensor,
        *,
        return_metrics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute Log-Det SNR loss on projected views ``(V, B, D)``."""
        validate_views(views)
        dev_type = autocast_device_type(views)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            l_w, _, _, l_t, metrics = _cluster_lw_anova_cholesky(
                views,
                factor_noise=True,
                shrink=self.shrink,
                chol_floor_rel=self.chol_floor_rel,
                chol_floor_abs=self.chol_floor_abs,
                max_chol_retries=self.max_chol_retries,
            )
            log_det_t = torch.log(torch.diagonal(l_t).clamp_min(1e-30)).mean()
            log_det_w = torch.log(torch.diagonal(l_w).clamp_min(1e-30)).mean()
            loss = (log_det_w - log_det_t).to(dtype=torch.float32)

        return (loss, metrics) if return_metrics else loss
