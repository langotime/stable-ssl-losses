module

public import StableSSL.Common
public import StableSSL.Covariance
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Formal Lean 4 verification for the single-principle candidates and no-go theorems:
1. Exact `GL(k)` congruence invariance of unshrunk `MMSE(shrink=False)` vs isotropic-shrinkage
   equalization (showing why an isotropic target `μ • I` favors equal signal allocation under
   fixed signal trace, though empirical `PR` also depends on data spectrum and partial shrinkage).
2. Adaptive-`k` no-go theorems: mean-normalized top-`k` rewards rank-1 collapse, while
   fixed-denominator top-`k` always selects `k_max`.
3. `CLPR` (`Centroid Log-PR Debiased Signal Ratio`, `losses/projector_free.py`):
   - Exact global lower bound `0 ≤ clprLoss` (for `R_deb ≤ 1, 1 ≤ PR ≤ m`) and exact zero
     characterization (`R_deb = 1 ∧ PR = m`).
   - Exact rank-1 repulsion `1 - 1 / (1 + log m) ≤ clprLoss` (for `R_deb ≤ 1`) and strictly
     negative `∂L/∂R_deb < 0` at fixed `PR`.
   - White-noise penalty: from a clean rank-1 base (`R_deb = 1, V = 2`), any orthogonal
     white-noise variance `ε > 0` strictly increases `clprLoss`; more generally, local
     white-noise addition cannot lower `clprLoss` whenever `PR ≥ e` (`1 + log PR ≥ 2`).
   - Infinitesimal mode-entry cutoff `log P / (log P + 2)` (proved via `HasDerivAt`), which is
     strictly below `AMR`'s `1 - 2 / P` whenever `log P + 2 < P` (e.g., `P ≥ 4`).
-/

open Finset Matrix StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.CLPR

/-! ### 1. Unshrunk `MMSE` `GL(k)` Invariance vs Isotropic Shrinkage Equalization -/

/-- Exact `GL(k)` congruence invariance of unshrunk `MMSE(N, T) = tr(T⁻¹ N) / k`:
for ANY invertible matrix `A` (including arbitrary per-mode rescaling `diag(c_1, ..., c_k)`),
`mmse (A * N * Aᵀ) (A * T * Aᵀ) = mmse N T`. Hence unshrunk `MMSE` has zero preference
for flat vs heavy-tailed mode variance. -/
theorem mmse_gl_congruence_invariant {k : ℕ} {A N T : Mat k}
    (hA : IsUnit A.det) (hT : IsUnit T.det) :
    mmse (A * N * Aᵀ) (A * T * Aᵀ) = mmse N T := by
  have hAt : IsUnit (Aᵀ).det := by simpa [det_transpose] using hA
  have hAT : IsUnit (A * T).det := by
    rw [det_mul]
    exact hA.mul hT
  have hinv : (A * T * Aᵀ)⁻¹ = (Aᵀ)⁻¹ * T⁻¹ * A⁻¹ := by
    rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, Matrix.mul_assoc]
  unfold mmse
  rw [hinv]
  have htr : trace ((Aᵀ)⁻¹ * T⁻¹ * A⁻¹ * (A * N * Aᵀ)) = trace (T⁻¹ * N) := by
    have h1 : (Aᵀ)⁻¹ * T⁻¹ * A⁻¹ * (A * N * Aᵀ) = (Aᵀ)⁻¹ * (T⁻¹ * (A⁻¹ * A) * N * Aᵀ) := by
      simp only [Matrix.mul_assoc]
    rw [h1, nonsing_inv_mul A hA, Matrix.mul_one, trace_mul_comm (Aᵀ)⁻¹]
    simp only [Matrix.mul_assoc, mul_nonsing_inv Aᵀ hAt, Matrix.mul_one]
  rw [htr]

/-- Isotropic shrinkage equalization: when Ledoit-Wolf replaces anisotropic noise `W` by the
isotropic target `μ • I` (`μ > 0`), the uncoupled mode loss `(1/k) ∑ μ / (s_i + μ)` under
fixed signal trace `∑ s_i = S` is bounded below by the equal-variance (flat) value
`μ / (S / k + μ)`. Proof via Cauchy-Schwarz `(∑ u_i v_i)^2 ≤ (∑ u_i^2)(∑ v_i^2)`. -/
theorem shrunk_mmse_equal_allocation {k : ℕ} (hk : 0 < k) {μ : ℝ} (hμ : 0 < μ)
    (s : Fin k → ℝ) (hs : ∀ i, 0 ≤ s i) :
    let S := ∑ i : Fin k, s i
    μ / (S / (k : ℝ) + μ) ≤ (∑ i : Fin k, μ / (s i + μ)) / (k : ℝ) := by
  intro S
  have hk_pos : (0 : ℝ) < k := Nat.cast_pos.mpr hk
  have hpos : ∀ i : Fin k, 0 < s i + μ := fun i => add_pos_of_nonneg_of_pos (hs i) hμ
  have hsum_pos : 0 < ∑ i : Fin k, (s i + μ) :=
    sum_pos (fun i _ => hpos i) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hk⟩⟩)
  have hsum_eq : ∑ i : Fin k, (s i + μ) = S + (k : ℝ) * μ := by
    rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  -- Cauchy-Schwarz with u_i = √(s_i + μ), v_i = 1 / √(s_i + μ) gives k^2 ≤ (∑(s_i+μ))(∑ 1/(s_i+μ))
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin k))
    (fun i => Real.sqrt (s i + μ)) (fun i => 1 / Real.sqrt (s i + μ))
  have h_lhs : (∑ i : Fin k, Real.sqrt (s i + μ) * (1 / Real.sqrt (s i + μ))) = (k : ℝ) := by
    have h1 : ∀ i : Fin k, Real.sqrt (s i + μ) * (1 / Real.sqrt (s i + μ)) = 1 := fun i => by
      have hsq : Real.sqrt (s i + μ) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hpos i))
      field_simp [hsq]
    rw [sum_congr rfl fun i _ => h1 i, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have h_r1 : (∑ i : Fin k, (Real.sqrt (s i + μ)) ^ 2) = ∑ i : Fin k, (s i + μ) :=
    sum_congr rfl fun i _ => Real.sq_sqrt (hpos i).le
  have h_r2 : (∑ i : Fin k, (1 / Real.sqrt (s i + μ)) ^ 2) = ∑ i : Fin k, 1 / (s i + μ) :=
    sum_congr rfl fun i _ => by rw [div_pow, one_pow, Real.sq_sqrt (hpos i).le]
  rw [h_lhs, h_r1, h_r2, hsum_eq] at hcs
  have hden_pos : 0 < S / (k : ℝ) + μ := by
    have hS : 0 ≤ S := sum_nonneg fun i _ => hs i
    positivity
  have hsum_inv : (∑ i : Fin k, μ / (s i + μ)) = μ * ∑ i : Fin k, 1 / (s i + μ) := by
    rw [mul_sum]
    refine sum_congr rfl fun i _ => by ring
  rw [hsum_inv, div_le_div_iff₀ hden_pos hk_pos]
  have hscaled : μ * ((k : ℝ) ^ 2) ≤ μ * ((S + (k : ℝ) * μ) * ∑ i : Fin k, 1 / (s i + μ)) :=
    mul_le_mul_of_nonneg_left hcs hμ.le
  have hk_ne : (k : ℝ) ≠ 0 := ne_of_gt hk_pos
  have hden_eq : (S / (k : ℝ) + μ) * (k : ℝ) = S + (k : ℝ) * μ := by field_simp [hk_ne]
  have hmul_k : (μ * (k : ℝ)) * (k : ℝ) ≤ ((μ * ∑ i : Fin k, 1 / (s i + μ)) * (S / (k : ℝ) + μ)) * (k : ℝ) := by
    calc (μ * (k : ℝ)) * (k : ℝ)
        = μ * ((k : ℝ) ^ 2) := by ring
      _ ≤ μ * ((S + (k : ℝ) * μ) * ∑ i : Fin k, 1 / (s i + μ)) := hscaled
      _ = ((μ * ∑ i : Fin k, 1 / (s i + μ)) * (S / (k : ℝ) + μ)) * (k : ℝ) := by
        rw [← hden_eq]; ring
  exact le_of_mul_le_mul_right hmul_k hk_pos

/-! ### 2. Adaptive-`k` No-Go Theorems -/

/-- Mean-normalized adaptive top-`k` loss `L_mean(k) = 1 - (1/k) ∑_{i < k} r_i` for
descending sorted mode reliabilities `r_0 ≥ r_1 ≥ ...` is always minimized at rank `k = 1`,
creating an exact rank-1 collapse shortcut. -/
theorem adaptive_mean_top_k_collapse (r : ℕ → ℝ) (hanti : Antitone r) {k : ℕ} (hk : 1 ≤ k) :
    1 - r 0 ≤ 1 - (∑ i ∈ range k, r i) / (k : ℝ) := by
  have hk_pos : (0 : ℝ) < k := Nat.cast_pos.mpr (Nat.lt_of_lt_of_le Nat.zero_lt_one hk)
  have hsum : ∑ i ∈ range k, r i ≤ (k : ℝ) * r 0 := by
    calc ∑ i ∈ range k, r i
        ≤ ∑ _i ∈ range k, r 0 := sum_le_sum fun i _ => hanti (Nat.zero_le i)
      _ = (k : ℝ) * r 0 := by simp [nsmul_eq_mul]
  have hdiv : (∑ i ∈ range k, r i) / (k : ℝ) ≤ r 0 := (div_le_iff₀ hk_pos).mpr (by linarith)
  linarith

/-- Explicit numerical witness of the adaptive-`k` rank-1 collapse shortcut:
dropping a mode of reliability `0.50` alongside a `0.99` mode cuts `L_mean` from `0.255` to `0.01`. -/
theorem adaptive_mean_two_mode_witness :
    (1 : ℝ) - 0.99 < 1 - (0.99 + 0.50) / 2 := by
  norm_num

/-- Fixed-denominator top-`k` loss `L_fix(k) = 1 - (1/m) ∑_{i < k} r_i` is monotone
non-increasing in `k` for nonnegative reliabilities `r_i ≥ 0`, so it always prefers `k = m`. -/
theorem fixed_denom_top_k_monotone (r : ℕ → ℝ) (hr : ∀ i, 0 ≤ r i) {k₁ k₂ m : ℕ}
    (hm : 0 < m) (hle : k₁ ≤ k₂) :
    1 - (∑ i ∈ range k₂, r i) / (m : ℝ) ≤ 1 - (∑ i ∈ range k₁, r i) / (m : ℝ) := by
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hsum : ∑ i ∈ range k₁, r i ≤ ∑ i ∈ range k₂, r i :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hle) fun i _ _ => hr i
  have hdiv : (∑ i ∈ range k₁, r i) / (m : ℝ) ≤ (∑ i ∈ range k₂, r i) / (m : ℝ) :=
    div_le_div_of_nonneg_right hsum hm_pos.le
  linarith

/-! ### 3. `CLPR` Exact Global Bounds, Rank-1 Repulsion, and Gradient Sign -/

/-- Centroid Log-PR Debiased Signal Ratio (`CLPR`):
`L_CLPR(R_deb, P, m) = 1 - R_deb * (1 + log P) / (1 + log m)`. -/
def clprLoss (R_deb P : ℝ) (m : ℕ) : ℝ :=
  1 - R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ)))

/-- Global lower bound: `0 ≤ clprLoss R_deb P m` for all `R_deb ≤ 1`, `1 ≤ P ≤ m`, `1 ≤ m`. -/
theorem clpr_nonneg {R_deb P : ℝ} {m : ℕ} (hm : 1 ≤ m)
    (hR : R_deb ≤ 1) (hP1 : 1 ≤ P) (hPm : P ≤ (m : ℝ)) :
    0 ≤ clprLoss R_deb P m := by
  unfold clprLoss
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hlogP : 0 ≤ Real.log P := Real.log_nonneg hP1
  have hlogm : 0 ≤ Real.log (m : ℝ) := Real.log_nonneg hm1
  have hden : 0 < 1 + Real.log (m : ℝ) := by linarith
  have hlog_le : Real.log P ≤ Real.log (m : ℝ) := Real.log_le_log (by linarith) hPm
  have hfrac_nonneg : 0 ≤ (1 + Real.log P) / (1 + Real.log (m : ℝ)) :=
    div_nonneg (by linarith) hden.le
  have hfrac_le1 : (1 + Real.log P) / (1 + Real.log (m : ℝ)) ≤ 1 :=
    (div_le_one hden).mpr (by linarith)
  have hprod : R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ))) ≤ 1 := by
    calc R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ)))
        ≤ 1 * ((1 + Real.log P) / (1 + Real.log (m : ℝ))) :=
          mul_le_mul_of_nonneg_right hR hfrac_nonneg
      _ = (1 + Real.log P) / (1 + Real.log (m : ℝ)) := one_mul _
      _ ≤ 1 := hfrac_le1
  linarith

/-- Exact global minimum characterization: `clprLoss R_deb P m = 0 ↔ R_deb = 1 ∧ P = m`
for `R_deb ≤ 1`, `1 ≤ P ≤ m`, `1 ≤ m`. -/
theorem clpr_zero_iff {R_deb P : ℝ} {m : ℕ} (hm : 1 ≤ m)
    (hR : R_deb ≤ 1) (hP1 : 1 ≤ P) (hPm : P ≤ (m : ℝ)) :
    clprLoss R_deb P m = 0 ↔ R_deb = 1 ∧ P = (m : ℝ) := by
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hlogP : 0 ≤ Real.log P := Real.log_nonneg hP1
  have hlogm : 0 ≤ Real.log (m : ℝ) := Real.log_nonneg hm1
  have hden : 0 < 1 + Real.log (m : ℝ) := by linarith
  have hlog_le : Real.log P ≤ Real.log (m : ℝ) := Real.log_le_log (by linarith) hPm
  have hfrac_pos : 0 < (1 + Real.log P) / (1 + Real.log (m : ℝ)) :=
    div_pos (by linarith) hden
  have hfrac_le1 : (1 + Real.log P) / (1 + Real.log (m : ℝ)) ≤ 1 :=
    (div_le_one hden).mpr (by linarith)
  constructor
  · intro h0
    unfold clprLoss at h0
    have hprod1 : R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ))) = 1 := by linarith
    have hR1 : R_deb = 1 := by
      by_contra hne
      have hlt : R_deb < 1 := lt_of_le_of_ne hR hne
      have : R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ))) < 1 := by
        calc R_deb * ((1 + Real.log P) / (1 + Real.log (m : ℝ)))
            < 1 * ((1 + Real.log P) / (1 + Real.log (m : ℝ))) :=
              mul_lt_mul_of_pos_right hlt hfrac_pos
          _ ≤ 1 := by linarith
      linarith
    rw [hR1, one_mul] at hprod1
    have hlog_eq : Real.log P = Real.log (m : ℝ) := by
      have h1 : 1 + Real.log P = 1 + Real.log (m : ℝ) := (div_eq_one_iff_eq (ne_of_gt hden)).mp hprod1
      linarith
    have hP_eq : P = (m : ℝ) :=
      Real.log_injOn_pos (Set.mem_Ioi.mpr (by linarith)) (Set.mem_Ioi.mpr (by linarith)) hlog_eq
    exact ⟨hR1, hP_eq⟩
  · rintro ⟨rfl, rfl⟩
    unfold clprLoss
    rw [div_self (ne_of_gt hden)]
    ring

/-- Rank-1 repulsion bound: at `P = 1`, `clprLoss R_deb 1 m ≥ 1 - 1 / (1 + log m)`. -/
theorem clpr_rank_one_lower {R_deb : ℝ} {m : ℕ} (hm : 1 ≤ m) (hR : R_deb ≤ 1) :
    1 - 1 / (1 + Real.log (m : ℝ)) ≤ clprLoss R_deb 1 m := by
  unfold clprLoss
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hden : 0 < 1 + Real.log (m : ℝ) := by linarith [Real.log_nonneg hm1]
  rw [Real.log_one, add_zero]
  have hmul : R_deb * (1 / (1 + Real.log (m : ℝ))) ≤ 1 * (1 / (1 + Real.log (m : ℝ))) :=
    mul_le_mul_of_nonneg_right hR (div_nonneg zero_le_one hden.le)
  linarith

/-- Strictly negative derivative in `R_deb` everywhere (eliminating any `R_deb ≤ 0` trap):
`∂/∂R_deb clprLoss = -(1 + log P) / (1 + log m) ≤ -1 / (1 + log m) < 0`. -/
theorem clpr_hasDerivAt_R_deb {R_deb P : ℝ} {m : ℕ} (hm : 1 ≤ m) (hP1 : 1 ≤ P) :
    HasDerivAt (fun r => clprLoss r P m) (-((1 + Real.log P) / (1 + Real.log (m : ℝ)))) R_deb ∧
      -((1 + Real.log P) / (1 + Real.log (m : ℝ))) ≤ -(1 / (1 + Real.log (m : ℝ))) ∧
      -(1 / (1 + Real.log (m : ℝ))) < 0 := by
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hlogP : 0 ≤ Real.log P := Real.log_nonneg hP1
  have hden : 0 < 1 + Real.log (m : ℝ) := by linarith [Real.log_nonneg hm1]
  refine ⟨?_, ?_, ?_⟩
  · unfold clprLoss
    have h1 := ((hasDerivAt_id R_deb).mul_const ((1 + Real.log P) / (1 + Real.log (m : ℝ)))).const_sub 1
    simpa using h1
  · have hge : 1 / (1 + Real.log (m : ℝ)) ≤ (1 + Real.log P) / (1 + Real.log (m : ℝ)) :=
      div_le_div_of_nonneg_right (by linarith) hden.le
    linarith
  · linarith [div_pos one_pos hden]

/-! ### 4. White-Noise Penalty & Exact Infinitesimal Mode-Entry `HasDerivAt` -/

/-- Exact white-noise penalty from a clean rank-1 base (`R_deb = 1, V = 2`):
adding any orthogonal pure within-view white-noise variance `ε > 0` yields reward
`(1 + 2 * log (1 + ε / 2)) / (1 + ε) < 1`, strictly increasing `clprLoss`. -/
theorem clpr_white_noise_clean_rank1_penalty {ε : ℝ} (hε : 0 < ε) :
    (1 + 2 * Real.log (1 + ε / 2)) / (1 + ε) < 1 := by
  have hpos : 0 < 1 + ε / 2 := by linarith
  have hne : (1 + ε / 2 : ℝ) ≠ 1 := by linarith
  have hlog : Real.log (1 + ε / 2) < (1 + ε / 2) - 1 :=
    Real.log_lt_sub_one_of_pos hpos hne
  have hden : 0 < 1 + ε := by linarith
  rw [div_lt_one hden]
  linarith

/-- General local white-noise safety above `P ≥ e`: whenever `P ≥ exp 1`, `R ≥ 0`, and `V ≥ 1`,
`2 / (1 + (V - 1) * R) ≤ 1 + log P`, so infinitesimal orthogonal white noise cannot increase
the `CLPR` reward `R * (1 + log P)`. -/
theorem clpr_white_noise_safe_above_e {P R V : ℝ}
    (hPe : Real.exp 1 ≤ P) (hR : 0 ≤ R) (hV : 1 ≤ V) :
    2 / (1 + (V - 1) * R) ≤ 1 + Real.log P := by
  have hexp_pos : 0 < Real.exp 1 := Real.exp_pos 1
  have hlogP : 1 ≤ Real.log P := by
    have := Real.log_le_log hexp_pos hPe
    rwa [Real.log_exp] at this
  have hden : 1 ≤ 1 + (V - 1) * R := by nlinarith
  have hdiv : 2 / (1 + (V - 1) * R) ≤ 2 := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  linarith

/-- Exact `HasDerivAt` for infinitesimal orthogonal mode entry `a ↦ R(a) * (1 + log P(a))`
at `a = 0`, where a new orthogonal mode with signal trace `s_deb`, centroid variance `s_B`,
and total variance `t` is added with weight `a`:
  - `R(a) = (S_deb + a * s_deb) / (T + a * t)`,
  - `P(a) = (S_B + a * s_B)^2 / (F_B + a^2 * s_B^2)` (so `P(0) = S_B^2 / F_B` and `P'(0) = 2 * P(0) * s_B / S_B`).
Yields the exact entry derivative `(s_deb - (S_deb / T) * t) / T * (1 + log (S_B^2 / F_B)) + (S_deb / T) * (2 * s_B / S_B)`. -/
theorem clpr_infinitesimal_entry_hasDerivAt
    {S_deb T S_B F_B s_deb t s_B : ℝ}
    (hT : 0 < T) (hSB : 0 < S_B) (hFB : 0 < F_B) :
    let R := S_deb / T
    let P := S_B ^ 2 / F_B
    HasDerivAt
      (fun a : ℝ =>
        ((S_deb + a * s_deb) / (T + a * t)) *
          (1 + Real.log ((S_B + a * s_B) ^ 2 / (F_B + a ^ 2 * s_B ^ 2))))
      (((s_deb - R * t) / T) * (1 + Real.log P) + R * (2 * s_B / S_B)) 0 := by
  intro R P
  have hT_ne : T ≠ 0 := ne_of_gt hT
  have hSB_ne : S_B ≠ 0 := ne_of_gt hSB
  have hFB_ne : F_B ≠ 0 := ne_of_gt hFB
  have hP_pos : 0 < P := div_pos (sq_pos_of_pos hSB) hFB
  -- Derivative of R(a) at a = 0
  have hR_num : HasDerivAt (fun a : ℝ => S_deb + a * s_deb) s_deb 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const s_deb).const_add S_deb
  have hR_den : HasDerivAt (fun a : ℝ => T + a * t) t 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const t).const_add T
  have hR_deriv : HasDerivAt (fun a : ℝ => (S_deb + a * s_deb) / (T + a * t))
      ((s_deb - R * t) / T) 0 := by
    have hq := hR_num.div hR_den (by simpa using hT_ne)
    convert hq using 1
    simp only [R, zero_mul, add_zero]
    field_simp [hT_ne]
  -- Derivative of P(a) at a = 0
  have hP_base : HasDerivAt (fun a : ℝ => S_B + a * s_B) s_B 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const s_B).const_add S_B
  have hP_num : HasDerivAt (fun a : ℝ => (S_B + a * s_B) ^ 2) (2 * S_B * s_B) 0 := by
    have hp := hP_base.pow 2
    convert hp using 1
    ring
  have hP_den : HasDerivAt (fun a : ℝ => F_B + a ^ 2 * s_B ^ 2) 0 0 := by
    have ha2 : HasDerivAt (fun a : ℝ => a ^ 2) (2 * (0 : ℝ) ^ (2 - 1)) 0 := hasDerivAt_pow 2 (0 : ℝ)
    have h1 := (ha2.mul_const (s_B ^ 2)).const_add F_B
    convert h1 using 1
    ring
  have hP_deriv : HasDerivAt
      (fun a : ℝ => (S_B + a * s_B) ^ 2 / (F_B + a ^ 2 * s_B ^ 2))
      (2 * S_B * s_B / F_B) 0 := by
    have hq := hP_num.div hP_den (by simpa using hFB_ne)
    convert hq using 1
    simp only [zero_mul, zero_pow (by norm_num : 2 ≠ 0), add_zero]
    field_simp [hFB_ne]
    ring
  have hlogP_deriv : HasDerivAt
      (fun a : ℝ => 1 + Real.log ((S_B + a * s_B) ^ 2 / (F_B + a ^ 2 * s_B ^ 2)))
      (2 * s_B / S_B) 0 := by
    have hval : (S_B + (0 : ℝ) * s_B) ^ 2 / (F_B + (0 : ℝ) ^ 2 * s_B ^ 2) = P := by
      simp [P]
    have hl := (hP_deriv.log (by rw [hval]; exact ne_of_gt hP_pos)).const_add 1
    convert hl using 1
    rw [hval]
    simp only [P]
    field_simp [hSB_ne, hFB_ne]
  have hprod := hR_deriv.mul hlogP_deriv
  convert hprod using 1
  simp only [R, P, zero_mul, zero_pow (by norm_num : 2 ≠ 0), add_zero]

/-- At a clean `V = 2` state (`R = 1`), `CLPR`'s exact infinitesimal mode-entry threshold
`log P / (log P + 2)` is strictly gentler than `AMR`'s `1 - 2 / P` whenever `log P + 2 < P`
(which holds for every `P ≥ 4`, e.g., `0.600` vs `0.900` at `P = 20`). -/
theorem clpr_clean_v2_threshold_lt_amr {P : ℝ} (hP : 1 < P) (hgap : Real.log P + 2 < P) :
    Real.log P / (Real.log P + 2) < 1 - 2 / P := by
  have hP_pos : 0 < P := by linarith
  have hden : 0 < Real.log P + 2 := by linarith [Real.log_pos hP]
  have h1 : Real.log P / (Real.log P + 2) = 1 - 2 / (Real.log P + 2) := by
    field_simp [ne_of_gt hden]
    ring
  rw [h1]
  have hdiv : 2 / P < 2 / (Real.log P + 2) := by
    rw [div_lt_div_iff₀ hP_pos hden]
    linarith
  linarith

end StableSSL.CLPR
