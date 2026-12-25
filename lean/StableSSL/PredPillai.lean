module

public import StableSSL.Common
public import StableSSL.Covariance
public import StableSSL.Shrinkage
public import StableSSL.Projectors.ConstructorLaws
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Formal properties of Future-Exclusive / Context-Normalized Within-Trajectory Predictive Pillai SNR
(`PredPillaiLWLoss` in `losses/predictive.py`):
1. Generalized single-Cholesky Pillai identity `pillai_factor_div` for arbitrary positive divisor
   `d > 0` (covering `d = N_T (M - 1)` for within-trajectory scatter and `d = N_T - 1` for between).
2. Boundedness `(0, 1]` and rank-dependent floor `1 - r / D ≤ L`.
3. Static-trajectory ID ceiling: constant targets per trajectory force `S_within = 0` and `L = 1`
   for any positive definite `N` (even at zero prediction residual).
4. Proportional-noise identity `L(c S, S) = c / (1 + c)`:
   - White-noise population baseline (`c = 1 ↦ 1 / 2`),
   - Permuted / uninformative predictor bound (`c ≥ 1 ↦ L ≥ 1 / 2`),
   - Well-separated AR(`ρ`) dynamics (`c = 1 - ρ²`, `0 < |ρ| < 1 ↦ (1 - ρ²) / (2 - ρ²) < 1 / 2`,
     strictly decreasing in `ρ²`).
5. Finite-`M` serial-dependence counterexample: `M = 2`, `D = 1` alternating targets `(a, -a)`
   with zero predictor yield `L = 1 / 3 < 1 / 2` despite zero predictive skill.
6. Joint orthogonal + scale invariance with relative jitter `jrel * (μ_pred + μ_S)`. -/

open Finset Matrix Real StableSSL.Covariance StableSSL.Projectors.ConstructorLaws

@[expose] public noncomputable section

namespace StableSSL.PredPillai

variable {M N_T D : ℕ}

/-- Generalized single-Cholesky Pillai identity for arbitrary positive real divisor `d > 0`.
Covers `d = N_T (M - 1)` when `F` has `N_T * M` within-trajectory centered rows. -/
theorem pillai_factor_div {R_rows : ℕ} {F : Matrix (Fin R_rows) (Fin D) ℝ} {N R : Mat D}
    {d : ℝ} (ht : R * Rᵀ = N + scatter F d) (hr : IsUnit R.det) (hd_div : 0 < d) (hd : 0 < D) :
    mmse N (N + scatter F d) = 1 - frobSq (R⁻¹ * Fᵀ) / (d * (D : ℝ)) := by
  have hunit : IsUnit (N + scatter F d).det := by
    rw [← ht, det_mul, det_transpose]
    exact hr.mul hr
  have htr : trace ((R * Rᵀ)⁻¹ * (Fᵀ * F)) = frobSq (R⁻¹ * Fᵀ) := by
    rw [frobSq_trace, transpose_mul, transpose_transpose, Matrix.mul_inv_rev,
      transpose_nonsing_inv, Matrix.mul_assoc, trace_mul_comm (Rᵀ)⁻¹]
    simp only [Matrix.mul_assoc]
  rw [pillai N (scatter F d) hunit hd, ← ht, scatter, Matrix.mul_smul, trace_smul, smul_eq_mul,
    htr]
  field_simp [hd_div.ne', hd.ne']

/-- Boundedness `(0, 1]` for any positive definite `N = L Lᵀ` and PSD target covariance `S`. -/
theorem pred_pillai_bounds {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) :
    mmse (L * Lᵀ) (L * Lᵀ + S) ∈ Set.Ioc (0 : ℝ) 1 :=
  (bounds hl hs hd).1

/-- Rank-dependent floor: if `rank(S) ≤ r`, then `mmse N (N + S) ≥ 1 - r / D`. -/
theorem pred_pillai_rank_floor {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef)
    (hd : 0 < D) {r : ℕ} (hr : S.rank ≤ r) :
    1 - (r : ℝ) / (D : ℝ) ≤ mmse (L * Lᵀ) (L * Lᵀ + S) := by
  have h1 := mmse_rank_floor hl hs hd
  have h2 : (S.rank : ℝ) / (D : ℝ) ≤ (r : ℝ) / (D : ℝ) :=
    div_le_div_of_nonneg_right (Nat.cast_le.mpr hr) (by positivity)
  linarith

/-- Within-trajectory centered targets for `N_T` trajectories and `M` windows per trajectory. -/
def withinCentered (Y : Fin N_T → Fin M → Fin D → ℝ) : Matrix (Fin N_T × Fin M) (Fin D) ℝ :=
  of fun im j => Y im.1 im.2 j - (M : ℝ)⁻¹ * ∑ m : Fin M, Y im.1 m j

/-- Static trajectory ID ceiling: if targets depend only on the trajectory (`Y i m = c i`),
every within-trajectory centered residual vanishes (`S_within = 0`), forcing `L = 1` for
**any** positive definite prediction noise `N` (including pure jitter at zero residual). -/
theorem static_trajectory_ceiling (c : Fin N_T → Fin D → ℝ) (hm : 0 < M)
    {N : Mat D} (hn : IsUnit N.det) (hd : 0 < D) (d : ℝ) :
    let Y : Fin N_T → Fin M → Fin D → ℝ := fun i _ j => c i j
    let Yc := withinCentered Y
    let S : Mat D := d⁻¹ • (Ycᵀ * Yc)
    S = 0 ∧ mmse N (N + S) = 1 := by
  intro Y Yc S
  have hM : (M : ℝ) ≠ 0 := by positivity
  have hYc : Yc = 0 := by
    ext im j
    simp only [Yc, withinCentered, Y, of_apply, Matrix.zero_apply,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hM]
    ring
  have hS : S = 0 := by simp [S, hYc]
  exact ⟨hS, by rw [hS, add_zero]; exact (no_signal hn hd).1⟩

/-- Proportional-noise population identity: when `N = c • S` for invertible `S` and `c > 0`,
the Predictive Pillai loss equals `c / (1 + c)` exactly. -/
theorem proportional_noise_value {S : Mat D} (hs : IsUnit S.det) {c : ℝ} (hc : 0 < c)
    (hd : 0 < D) :
    mmse (c • S) (c • S + S) = c / (1 + c) := by
  have h1c : (c + 1) ≠ 0 := by positivity
  have hsum : c • S + S = (c + 1) • S := by rw [add_smul, one_smul]
  have hinv : ((c + 1) • S)⁻¹ = (c + 1)⁻¹ • S⁻¹ := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.smul_mul, Matrix.mul_smul, mul_nonsing_inv _ hs, smul_smul, mul_inv_cancel₀ h1c,
      one_smul]
  rw [mmse, hsum, hinv, Matrix.smul_mul, Matrix.mul_smul, nonsing_inv_mul _ hs,
    smul_smul, trace_smul, trace_one, Fintype.card_fin, smul_eq_mul]
  field_simp [hd.ne', h1c]
  ring

/-- White-noise population baseline (`N = S ↦ L = 1 / 2`, NOT `1.0`). -/
theorem white_noise_half {S : Mat D} (hs : IsUnit S.det) (hd : 0 < D) :
    mmse S (S + S) = 1 / 2 := by
  have h := proportional_noise_value hs zero_lt_one hd
  rw [one_smul] at h
  norm_num at h ⊢
  exact h

/-- Permuted or uninformative predictor bound: `N = c • S` with `c ≥ 1` gives `L ≥ 1 / 2`. -/
theorem permuted_ge_half {S : Mat D} (hs : IsUnit S.det) {c : ℝ} (hc : 1 ≤ c) (hd : 0 < D) :
    1 / 2 ≤ mmse (c • S) (c • S + S) := by
  rw [proportional_noise_value hs (by linarith) hd]
  have hpos : 0 < 1 + c := by linarith
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hpos]
  linarith

/-- Well-separated AR(`ρ`) population law: when `N = (1 - ρ²) • S` (`0 < |ρ| < 1`, `S` invertible),
`L = (1 - ρ²) / (2 - ρ²)`, which is strictly below the white-noise baseline `1 / 2`. -/
theorem smooth_ar_population {S : Mat D} (hs : IsUnit S.det) {ρ : ℝ}
    (hρ_pos : 0 < |ρ|) (hρ_lt : |ρ| < 1) (hd : 0 < D) :
    let c := 1 - ρ ^ 2
    mmse (c • S) (c • S + S) = (1 - ρ ^ 2) / (2 - ρ ^ 2) ∧
    mmse (c • S) (c • S + S) < 1 / 2 := by
  intro c
  have hρ2_pos : 0 < ρ ^ 2 := by
    have : 0 < |ρ| ^ 2 := sq_pos_of_pos hρ_pos
    simpa [sq_abs] using this
  have hρ2_lt : ρ ^ 2 < 1 := by
    have : |ρ| ^ 2 < 1 ^ 2 := sq_lt_sq' (by linarith) hρ_lt
    simpa [sq_abs] using this
  have hc_pos : 0 < c := by linarith
  have heq : mmse (c • S) (c • S + S) = (1 - ρ ^ 2) / (2 - ρ ^ 2) := by
    rw [proportional_noise_value hs hc_pos hd]
    congr 1
    ring
  refine ⟨heq, ?_⟩
  rw [heq]
  have hden : 0 < 2 - ρ ^ 2 := by linarith
  rw [div_lt_div_iff₀ hden (by norm_num : (0 : ℝ) < 2)]
  linarith

/-- Monotonicity of `(1 - r) / (2 - r)` in `r = ρ² ∈ [0, 1)`: higher predictability strictly
lowers the population Predictive Pillai loss. -/
theorem smooth_ar_strict_decreasing {r₁ r₂ : ℝ} (h₁ : r₁ < r₂) (h₂ : r₂ < 1) :
    (1 - r₂) / (2 - r₂) < (1 - r₁) / (2 - r₁) := by
  have hd1 : 0 < 2 - r₁ := by linarith
  have hd2 : 0 < 2 - r₂ := by linarith
  rw [div_lt_div_iff₀ hd2 hd1]
  nlinarith

/-- Explicit finite-`M` serial-dependence counterexample:
for `M = 2`, `D = 1`, alternating targets `y = (a, -a)` (`a ≠ 0`) and a useless zero predictor
`ŷ = (0, 0)`, the unbiased within-trajectory variance is `S = 2 a²` while the prediction error
second moment is `N = a²`, giving `L = 1 / 3 < 1 / 2` despite zero predictive skill. -/
theorem alternating_target_counterexample {a : ℝ} (ha : a ≠ 0) :
    let y : Fin 2 → ℝ := fun m => if m = 0 then a else -a
    let y_bar : ℝ := (2 : ℝ)⁻¹ * ∑ m : Fin 2, y m
    let s_within : ℝ := (1 : ℝ)⁻¹ * ∑ m : Fin 2, (y m - y_bar) ^ 2
    let n_pred : ℝ := (2 : ℝ)⁻¹ * ∑ m : Fin 2, (0 - y m) ^ 2
    y_bar = 0 ∧ s_within = 2 * a ^ 2 ∧ n_pred = a ^ 2 ∧
    n_pred / (n_pred + s_within) = 1 / 3 := by
  intro y y_bar s_within n_pred
  have hybar : y_bar = 0 := by
    simp [y_bar, y, Fin.sum_univ_two]
  have hs : s_within = 2 * a ^ 2 := by
    simp [s_within, hybar, y]
  have hn : n_pred = a ^ 2 := by
    simp [n_pred, y]
  refine ⟨hybar, hs, hn, ?_⟩
  rw [hn, hs]
  have ha2 : a ^ 2 ≠ 0 := pow_ne_zero 2 ha
  field_simp [ha2]
  ring

/-- Joint Euclidean similarity invariance (`(ŷ, y) ↦ (a Q ŷ, a Q y)`, `a ≠ 0`, `Qᵀ Q = I`)
with the combined-trace relative jitter `jrel * (μ_pred + μ_S)` used by `PredPillaiLWLoss`
above absolute numerical floors. Combine with `ConstructorLaws.lw_alpha_orth_scale_invariant`
(applied to `X_n = e_n e_nᵀ` for i.i.d. LW or `X_i = W_i` for trajectory-clustered LW) for
full invariance of the recomputed shrinkage coefficient `α_LW`. -/
theorem pred_pillai_orth_scale_invariant (W S : Mat D) (Q : Mat D) (hq : Qᵀ * Q = 1)
    {a : ℝ} (ha : a ≠ 0) (α jrel : ℝ) :
    let W' := (a ^ 2) • (Qᵀ * W * Q)
    let S' := (a ^ 2) • (Qᵀ * S * Q)
    let μ_W := W.trace / D
    let μ_S := S.trace / D
    let μ_W' := W'.trace / D
    let μ_S' := S'.trace / D
    let N := noise W α (jrel * (μ_W + μ_S))
    let N' := noise W' α (jrel * (μ_W' + μ_S'))
    N' = (a ^ 2) • (Qᵀ * N * Q) ∧
    mmse N' (N' + S') = mmse N (N + S) := by
  intro W' S' μ_W μ_S μ_W' μ_S' N N'
  have hQunit : IsUnit Q.det := by
    have hdet : Q.det * Q.det = 1 := by
      have := congrArg Matrix.det hq
      rwa [det_mul, det_transpose, det_one] at this
    exact isUnit_iff_exists_inv.mpr ⟨Q.det, hdet⟩
  have hPunit : IsUnit ((a • Qᵀ).det) := by
    rw [det_smul, det_transpose, Fintype.card_fin]
    exact (IsUnit.mk0 a ha).pow D |>.mul hQunit
  have hμW' : μ_W' = a ^ 2 * μ_W := by
    simp only [μ_W', μ_W, W', trace_smul, smul_eq_mul, (orth_frobSq_trace W Q hq).2, mul_div_assoc]
  have hμS' : μ_S' = a ^ 2 * μ_S := by
    simp only [μ_S', μ_S, S', trace_smul, smul_eq_mul, (orth_frobSq_trace S Q hq).2, mul_div_assoc]
  have hN' : N' = (a ^ 2) • (Qᵀ * N * Q) := by
    have htr : W'.trace / (D : ℝ) = a ^ 2 * (W.trace / (D : ℝ)) := hμW'
    simp only [N', N, noise, htr, hμW', hμS', W', Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_one, hq, smul_add, smul_smul]
    congr 1
    · congr 1
      · ring_nf
      · congr 1; ring
    · congr 1; ring
  have hcongN : N' = (a • Qᵀ) * N * (a • Qᵀ)ᵀ := by
    rw [hN', transpose_smul, transpose_transpose, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.smul_mul, smul_smul, sq]
  have hcongT : N' + S' = (a • Qᵀ) * (N + S) * (a • Qᵀ)ᵀ := by
    rw [hN', show S' = (a ^ 2) • (Qᵀ * S * Q) from rfl, ← smul_add, ← Matrix.add_mul,
      ← Matrix.mul_add, transpose_smul, transpose_transpose, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.smul_mul, smul_smul, sq]
  refine ⟨hN', ?_⟩
  rw [hcongT, hcongN]
  exact (congruence N (N + S) (a • Qᵀ) hPunit).1

end StableSSL.PredPillai
