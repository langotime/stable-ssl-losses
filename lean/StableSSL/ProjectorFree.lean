module

public import StableSSL.Common
public import StableSSL.Helmert
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Formal Lean 4 proofs for `losses/projector_free.py`:
1. Direct matrix-level cross-view diversity bounds (`xview_matrix_cauchy_schwarz_min`,
   `xviewMatrixCosDiv_bounds`) proved directly on `Matrix (Fin (b + 1)) (Fin D) ℝ` via
   `StableSSL.Covariance.helmert_center` with NO external SVD abstraction.
2. Exact Zero-`D×D` Frobenius identity `frobSq (C_Aᵀ * C_B) = trace ((C_A * C_Aᵀ) * (C_B * C_Bᵀ))`.
3. Exact all-distinct-pairs cross-view debiasing identity (`unbiased_cross_view_scalar_identity`).
4. Complete derivative analysis (in BOTH signal `s` AND noise `ω`) for:
   - original reliability loss (constructive counterexample proving weak-mode suppression),
   - stop-grad weighted reliability (`CrossFitReliabilityLoss(weighting="sg")`), and
   - rank-normalized squared reliability (`CrossFitReliabilityLoss(weighting="rank")`).
5. Exact rank-normalized nuclear bound validating `min(d_inv, B - 1)` in `SplitSoftNSRLoss`.
-/

open Finset Matrix StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.ProjectorFree

/-- Cauchy–Schwarz sum inequality on `Fin r`: `(∑ i, a i)^2 ≤ r * ∑ i, (a i)^2`. -/
theorem sq_sum_le_card_mul_sum_sq {r : ℕ} (a : Fin r → ℝ) :
    (∑ i : Fin r, a i) ^ 2 ≤ (r : ℝ) * ∑ i : Fin r, (a i) ^ 2 := by
  have h0 : 0 ≤ ∑ i : Fin r, ∑ j : Fin r, (a i - a j) ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have h_expand :
      ∑ i : Fin r, ∑ j : Fin r, (a i - a j) ^ 2 =
        2 * (r : ℝ) * (∑ i : Fin r, (a i) ^ 2) - 2 * (∑ i : Fin r, a i) ^ 2 := by
    have h_inner : ∀ i : Fin r,
        ∑ j : Fin r, (a i - a j) ^ 2 =
          (r : ℝ) * (a i) ^ 2 - 2 * a i * (∑ j : Fin r, a j) + ∑ j : Fin r, (a j) ^ 2 := by
      intro i
      have : ∀ j : Fin r, (a i - a j) ^ 2 = (a i) ^ 2 - 2 * a i * a j + (a j) ^ 2 := fun j => by ring
      simp_rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp_rw [h_inner, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [show (∑ i : Fin r, 2 * a i) = 2 * ∑ i : Fin r, a i by rw [← Finset.mul_sum]]
    ring
  linarith

/-- For any square `n × n` real matrix `M`, `(trace M)^2 ≤ n * frobSq M`. -/
theorem trace_sq_le_card_mul_frobSq {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) :
    (trace M) ^ 2 ≤ (n : ℝ) * frobSq M := by
  have hdiag : (∑ i : Fin n, M i i ^ 2) ≤ frobSq M := by
    unfold frobSq
    refine Finset.sum_le_sum fun i _ => ?_
    exact Finset.single_le_sum (fun j _ => sq_nonneg (M i j)) (mem_univ i)
  calc
    (trace M) ^ 2 = (∑ i : Fin n, M i i) ^ 2 := rfl
    _ ≤ (n : ℝ) * ∑ i : Fin n, M i i ^ 2 := sq_sum_le_card_mul_sum_sq (fun i => M i i)
    _ ≤ (n : ℝ) * frobSq M := mul_le_mul_of_nonneg_left hdiag (Nat.cast_nonneg n)

/-- Exact Zero-`D×D` Frobenius identity matching `_xview_cos_diversity`:
`frobSq (C_Aᵀ * C_B) = trace ((C_A * C_Aᵀ) * (C_B * C_Bᵀ))` for any `B × D` matrices. -/
theorem xview_zero_dxd_frob_identity {B D : ℕ}
    (CA CB : Matrix (Fin B) (Fin D) ℝ) :
    frobSq (CAᵀ * CB) = trace ((CA * CAᵀ) * (CB * CBᵀ)) := by
  rw [frobSq_trace, transpose_mul, transpose_transpose]
  calc
    trace (CAᵀ * CB * (CBᵀ * CA))
        = trace (CA * (CAᵀ * CB * CBᵀ)) := by
          rw [← Matrix.mul_assoc, trace_mul_comm (CAᵀ * CB * CBᵀ) CA]
    _ = trace ((CA * CAᵀ) * (CB * CBᵀ)) := by simp only [Matrix.mul_assoc]

/-- For any orthonormal projection matrix `U : D × k` (`Uᵀ * U = 1`) whose column span
contains all columns of `M` (`U * (Uᵀ * M) = M`), `(trace M)^2 ≤ k * frobSq M`.
Proved purely by matrix algebra without SVD! -/
theorem trace_sq_le_subspace_mul_frobSq {D k : ℕ}
    (M : Matrix (Fin D) (Fin D) ℝ) (U : Matrix (Fin D) (Fin k) ℝ)
    (hU : Uᵀ * U = 1) (hspan : U * (Uᵀ * M) = M) :
    (trace M) ^ 2 ≤ (k : ℝ) * frobSq M := by
  have htr : trace M = trace (Uᵀ * M * U) := by
    conv_lhs => rw [← hspan]
    rw [trace_mul_comm, Matrix.mul_assoc]
  have hfrob_le : frobSq (Uᵀ * M * U) ≤ frobSq M := by
    set K : Matrix (Fin k) (Fin D) ℝ := Uᵀ * M
    set P : Matrix (Fin D) (Fin D) ℝ := 1 - U * Uᵀ
    have hP_sym : Pᵀ = P := by
      simp [P, transpose_sub, transpose_one, transpose_mul, transpose_transpose]
    have hP_idem : P * P = P := by
      simp only [P, Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one]
      rw [Matrix.mul_assoc U Uᵀ (U * Uᵀ), ← Matrix.mul_assoc Uᵀ U Uᵀ, hU, Matrix.one_mul]
      abel
    have hdiff_nonneg : 0 ≤ frobSq (K * P) :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hK_frob : frobSq K = frobSq M := by
      rw [frobSq_trace, frobSq_trace]
      change trace ((Uᵀ * M) * (Uᵀ * M)ᵀ) = trace (M * Mᵀ)
      rw [transpose_mul, transpose_transpose, ← Matrix.mul_assoc,
        trace_mul_comm (Uᵀ * M * Mᵀ) U, ← Matrix.mul_assoc U (Uᵀ * M) Mᵀ, hspan]
    have hKP_frob : frobSq (K * P) = frobSq K - frobSq (K * U) := by
      rw [frobSq_trace, frobSq_trace, frobSq_trace, transpose_mul K P, hP_sym,
        transpose_mul K U]
      have h1 : K * P * (P * Kᵀ) = K * P * Kᵀ := by
        rw [Matrix.mul_assoc K P (P * Kᵀ), ← Matrix.mul_assoc P P Kᵀ, hP_idem]
        simp only [Matrix.mul_assoc]
      rw [h1]
      change trace (K * (1 - U * Uᵀ) * Kᵀ) = trace (K * Kᵀ) - trace (K * U * (Uᵀ * Kᵀ))
      rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, trace_sub]
      congr 1
      simp only [Matrix.mul_assoc]
    linarith
  calc
    (trace M) ^ 2 = (trace (Uᵀ * M * U)) ^ 2 := by rw [htr]
    _ ≤ (k : ℝ) * frobSq (Uᵀ * M * U) := trace_sq_le_card_mul_frobSq (Uᵀ * M * U)
    _ ≤ (k : ℝ) * frobSq M := mul_le_mul_of_nonneg_left hfrob_le (Nat.cast_nonneg k)

/-- Direct matrix Cauchy–Schwarz bound on centered `B × D` view-half matrices (`B = b + 1`):
1. Always `(trace (CAᵀ * CB))^2 ≤ D * frobSq (CAᵀ * CB)`.
2. For any orthonormal basis `U : D × k` (`k ≤ b`) spanning the Helmert contrast rows
   `At = (helmert b)ᵀ * A`, `(trace (CAᵀ * CB))^2 ≤ min(D, k) * frobSq (CAᵀ * CB)`.
No external SVD assumption is needed. -/
theorem xview_matrix_cauchy_schwarz_min {b D k : ℕ}
    (A B : Matrix (Fin (b + 1)) (Fin D) ℝ)
    (U : Matrix (Fin D) (Fin k) ℝ)
    (hU : Uᵀ * U = 1)
    (hA_span : U * (Uᵀ * ((helmert b)ᵀ * A)ᵀ) = ((helmert b)ᵀ * A)ᵀ) :
    let CA := center A
    let CB := center B
    (trace (CAᵀ * CB)) ^ 2 ≤ (min D k : ℝ) * frobSq (CAᵀ * CB) := by
  intro CA CB
  have hD : (trace (CAᵀ * CB)) ^ 2 ≤ (D : ℝ) * frobSq (CAᵀ * CB) :=
    trace_sq_le_card_mul_frobSq (CAᵀ * CB)
  let Q := helmert b
  let At : Matrix (Fin b) (Fin D) ℝ := Qᵀ * A
  let Bt : Matrix (Fin b) (Fin D) ℝ := Qᵀ * B
  have hprod : CAᵀ * CB = Atᵀ * Bt := by
    have hCA : CA = Q * At := (helmert_center A).symm
    have hCB : CB = Q * Bt := (helmert_center B).symm
    rw [hCA, hCB, transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ Q,
      helmert_orthonormal, Matrix.one_mul]
  have hM_span : U * (Uᵀ * (CAᵀ * CB)) = CAᵀ * CB := by
    rw [hprod, ← Matrix.mul_assoc Uᵀ Atᵀ Bt, ← Matrix.mul_assoc U (Uᵀ * Atᵀ) Bt, hA_span]
  have hk : (trace (CAᵀ * CB)) ^ 2 ≤ (k : ℝ) * frobSq (CAᵀ * CB) :=
    trace_sq_le_subspace_mul_frobSq (CAᵀ * CB) U hU hM_span
  rcases le_total (D : ℝ) (k : ℝ) with h | h
  · rw [min_eq_left h]; exact hD
  · rw [min_eq_right h]; exact hk

/-- Direct matrix-level smooth cosine cross-view diversity (matching `_xview_cos_diversity`
at `eps = 0`) and its exact `[0, 2]` bounds for any rank-`k ≤ b` centered view halves. -/
def xviewMatrixCosDiv {b D : ℕ} (r : ℕ) (A B : Matrix (Fin (b + 1)) (Fin D) ℝ) : ℝ :=
  let CA := center A
  let CB := center B
  1 - trace (CAᵀ * CB) / Real.sqrt ((r : ℝ) * frobSq (CAᵀ * CB))

theorem xviewMatrixCosDiv_bounds {b D k : ℕ} (hD : 1 ≤ D) (hk : 1 ≤ k) (hkb : k ≤ b)
    (A B : Matrix (Fin (b + 1)) (Fin D) ℝ)
    (U : Matrix (Fin D) (Fin k) ℝ)
    (hU : Uᵀ * U = 1)
    (hA_span : U * (Uᵀ * ((helmert b)ᵀ * A)ᵀ) = ((helmert b)ᵀ * A)ᵀ)
    (hE : 0 < frobSq ((center A)ᵀ * center B)) :
    0 ≤ xviewMatrixCosDiv (min D b) A B ∧ xviewMatrixCosDiv (min D b) A B ≤ 2 := by
  have hr_pos : (0 : ℝ) < (min D b : ℝ) := by
    have : 1 ≤ min D b := le_min hD (le_trans hk hkb)
    exact_mod_cast this
  have hden_pos : 0 < (min D b : ℝ) * frobSq ((center A)ᵀ * center B) := mul_pos hr_pos hE
  have hsqrt_pos : 0 < Real.sqrt ((min D b : ℝ) * frobSq ((center A)ᵀ * center B)) :=
    Real.sqrt_pos.mpr hden_pos
  have hcs_k := xview_matrix_cauchy_schwarz_min A B U hU hA_span
  have hmin_le : (min D k : ℝ) ≤ (min D b : ℝ) := by
    exact_mod_cast (min_le_min_left D hkb)
  have hcs : (trace ((center A)ᵀ * center B)) ^ 2 ≤
      (min D b : ℝ) * frobSq ((center A)ᵀ * center B) :=
    hcs_k.trans (mul_le_mul_of_nonneg_right hmin_le (le_of_lt hE))
  have habs : |trace ((center A)ᵀ * center B)| ≤
      Real.sqrt ((min D b : ℝ) * frobSq ((center A)ᵀ * center B)) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hcs
  have hbd := abs_le.mp habs
  have h1 : trace ((center A)ᵀ * center B) /
      Real.sqrt ((min D b : ℝ) * frobSq ((center A)ᵀ * center B)) ≤ 1 :=
    (div_le_one hsqrt_pos).mpr hbd.2
  have h2 : -1 ≤ trace ((center A)ᵀ * center B) /
      Real.sqrt ((min D b : ℝ) * frobSq ((center A)ᵀ * center B)) := by
    rw [le_div_iff₀ hsqrt_pos]
    linarith [hbd.1]
  unfold xviewMatrixCosDiv
  dsimp only
  rw [Nat.cast_min]
  constructor <;> linarith

/-- Exact all-distinct-pairs cross-view debiasing identity:
`(1 / (V(V-1))) ∑_{u ≠ v} z_u z_v = z̄^2 - withinVar(z) / (V - 1)`. -/
def viewMean {V : ℕ} (z : Fin V → ℝ) : ℝ := (∑ v : Fin V, z v) / (V : ℝ)
def withinVar {V : ℕ} (z : Fin V → ℝ) : ℝ := (∑ v : Fin V, (z v - viewMean z) ^ 2) / (V : ℝ)
def crossViewMoment {V : ℕ} (z : Fin V → ℝ) : ℝ :=
  (∑ u : Fin V, ∑ v ∈ univ.erase u, z u * z v) / ((V : ℝ) * ((V : ℝ) - 1))

theorem unbiased_cross_view_scalar_identity {V : ℕ} (hV : 2 ≤ V) (z : Fin V → ℝ) :
    crossViewMoment z = (viewMean z) ^ 2 - withinVar z / ((V : ℝ) - 1) := by
  have hV_pos : (0 : ℝ) < (V : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) hV)
  have hVm1_pos : (0 : ℝ) < (V : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (V : ℝ) := by exact_mod_cast hV
    linarith
  have hV_ne : (V : ℝ) ≠ 0 := ne_of_gt hV_pos
  have hVm1_ne : (V : ℝ) - 1 ≠ 0 := ne_of_gt hVm1_pos
  set S : ℝ := ∑ v : Fin V, z v
  set Q : ℝ := ∑ v : Fin V, (z v) ^ 2
  have h_off : ∑ u : Fin V, ∑ v ∈ univ.erase u, z u * z v = S ^ 2 - Q := by
    have h_each : ∀ u : Fin V, ∑ v ∈ univ.erase u, z u * z v = z u * S - (z u) ^ 2 := by
      intro u
      have h1 := Finset.add_sum_erase (s := (univ : Finset (Fin V))) (f := fun v => z u * z v) (mem_univ u)
      have h2 : ∑ v : Fin V, z u * z v = z u * S := by rw [← Finset.mul_sum]
      linarith [show z u * z u = (z u) ^ 2 by ring]
    simp_rw [h_each, Finset.sum_sub_distrib, ← Finset.sum_mul]
    ring
  have h_within : ∑ v : Fin V, (z v - viewMean z) ^ 2 = Q - S ^ 2 / (V : ℝ) := by
    have h_exp : ∑ v : Fin V, (z v - viewMean z) ^ 2 =
        (∑ v : Fin V, (z v) ^ 2) - 2 * viewMean z * (∑ v : Fin V, z v) +
        ∑ _v : Fin V, (viewMean z) ^ 2 := by
      have : ∀ v : Fin V, (z v - viewMean z) ^ 2 =
          (z v) ^ 2 - 2 * viewMean z * z v + (viewMean z) ^ 2 := fun v => by ring
      simp_rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [h_exp, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    unfold viewMean
    field_simp [hV_ne]
    ring
  unfold crossViewMoment withinVar viewMean
  rw [h_off]
  change (S ^ 2 - Q) / ((V : ℝ) * ((V : ℝ) - 1)) =
    (S / (V : ℝ)) ^ 2 - ((∑ v : Fin V, (z v - viewMean z) ^ 2) / (V : ℝ)) / ((V : ℝ) - 1)
  rw [h_within]
  field_simp [hV_ne, hVm1_ne]
  ring

/-! ### Complete Derivative Analysis of Reliability Losses (Signal `s` AND Noise `ω`) -/

/-- Counterexample proving why the un-detached signal-weighted reliability loss
`1 - (s1^2/(s1+w1) + s2^2/(s2+w2)) / (s1 + s2)` suffers winner-take-all collapse:
with one clean mode `(s1=1, w1=0)` and one noisy invariant mode `(s2=1, w2=3)`,
the partial derivative w.r.t. `s2` is STRICTLY POSITIVE (`+3/32 > 0`), so gradient
descent actively suppresses the weaker invariant mode `s2 -> 0`! -/
theorem original_reliability_suppresses_weak_mode :
    HasDerivAt (fun s2 : ℝ => 1 - (1 + s2 ^ 2 / (s2 + 3)) / (1 + s2)) (3 / 32 : ℝ) 1 := by
  have h1 : HasDerivAt (fun s2 : ℝ => s2 + 3) 1 (1 : ℝ) := (hasDerivAt_id (1 : ℝ)).add_const 3
  have h2 : HasDerivAt (fun s2 : ℝ => s2 ^ 2) 2 (1 : ℝ) := by
    simpa using (hasDerivAt_pow 2 (1 : ℝ))
  have h3 := h2.div h1 (by norm_num : (1 : ℝ) + 3 ≠ 0)
  have h4 := h3.const_add (1 : ℝ)
  have h5 : HasDerivAt (fun s2 : ℝ => 1 + s2) 1 (1 : ℝ) := (hasDerivAt_id (1 : ℝ)).const_add 1
  have h6 := h4.div h5 (by norm_num : (1 : ℝ) + 1 ≠ 0)
  have h7 := h6.const_sub (1 : ℝ)
  have h7' : HasDerivAt (fun s2 : ℝ => 1 - (1 + s2 ^ 2 / (s2 + 3)) / (1 + s2))
      (-(((2 * ((1 : ℝ) + 3) - 1 ^ 2 * 1) / (1 + 3) ^ 2 * (1 + 1) -
        (1 + 1 ^ 2 / (1 + 3)) * 1) / (1 + 1) ^ 2)) 1 := by
    simpa using h7
  have hval : (-(((2 * ((1 : ℝ) + 3) - 1 ^ 2 * 1) / (1 + 3) ^ 2 * (1 + 1) -
      (1 + 1 ^ 2 / (1 + 3)) * 1) / (1 + 1) ^ 2)) = 3 / 32 := by norm_num
  rwa [hval] at h7'

/-- Stop-grad weighted reliability mode penalty (`CrossFitReliabilityLoss(weighting="sg")`):
`p * (1 - s / (s + ω))` with detached `p ≥ 0`.
1. Derivative w.r.t. signal `s` is `-p * ω / (s + ω)^2 ≤ 0` ALWAYS (never suppresses weak modes!).
2. Derivative w.r.t. noise `ω` is `+p * s / (s + ω)^2 ≥ 0`, identically `0` at `s = 0`! -/
theorem sg_reliability_hasDerivAt_s {p s ω : ℝ} (hs : 0 ≤ s) (hω : 0 < ω) :
    HasDerivAt (fun x => p * (1 - x / (x + ω))) (-(p * ω / (s + ω) ^ 2)) s := by
  have hden : s + ω ≠ 0 := ne_of_gt (by linarith)
  have h1 : HasDerivAt (fun x => x + ω) 1 s := (hasDerivAt_id s).add_const ω
  have h2 := (hasDerivAt_id s).div h1 hden
  have h3 := h2.const_sub (1 : ℝ)
  have h4 := h3.const_mul p
  have h4' : HasDerivAt (fun x => p * (1 - x / (x + ω)))
      (p * -((1 * (s + ω) - s * 1) / (s + ω) ^ 2)) s := by
    simpa using h4
  have hval : p * -((1 * (s + ω) - s * 1) / (s + ω) ^ 2) = -(p * ω / (s + ω) ^ 2) := by ring
  rwa [hval] at h4'

theorem sg_reliability_nonpos_s_deriv {p s ω : ℝ} (hp : 0 ≤ p) (hω : 0 < ω) :
    -(p * ω / (s + ω) ^ 2) ≤ 0 := by
  have : 0 ≤ p * ω / (s + ω) ^ 2 := div_nonneg (mul_nonneg hp (le_of_lt hω)) (sq_nonneg _)
  linarith

theorem sg_reliability_hasDerivAt_omega {p s ω : ℝ} (hs : 0 ≤ s) (hω : 0 < ω) :
    HasDerivAt (fun w => p * (1 - s / (s + w))) (p * s / (s + ω) ^ 2) ω := by
  have hden : s + ω ≠ 0 := ne_of_gt (by linarith)
  have h1 : HasDerivAt (fun w => s + w) 1 ω := (hasDerivAt_id ω).const_add s
  have h2 := (hasDerivAt_const ω s).div h1 hden
  have h3 := h2.const_sub (1 : ℝ)
  have h4 := h3.const_mul p
  have h4' : HasDerivAt (fun w => p * (1 - s / (s + w)))
      (p * -((0 * (s + ω) - s * 1) / (s + ω) ^ 2)) ω := by
    simpa using h4
  have hval : p * -((0 * (s + ω) - s * 1) / (s + ω) ^ 2) = p * s / (s + ω) ^ 2 := by ring
  rwa [hval] at h4'

theorem sg_reliability_zero_nuis_grad {p ω : ℝ} (hω : 0 < ω) :
    HasDerivAt (fun w => p * (1 - (0 : ℝ) / (0 + w))) 0 ω := by
  simpa using sg_reliability_hasDerivAt_omega (p := p) (s := 0) le_rfl hω

/-- Rank-normalized squared reliability loss (`CrossFitReliabilityLoss(weighting="rank")`):
`1 - (1 / m) ∑_k (s_k / (s_k + ω_k))^2` with `K ≤ m`. -/
def rankReliabilityLoss {K : ℕ} (m : ℕ) (s ω : Fin K → ℝ) : ℝ :=
  1 - (∑ k : Fin K, (s k / (s k + ω k)) ^ 2) / (m : ℝ)

theorem rankReliabilityLoss_bounds {K m : ℕ} (hKm : K ≤ m) (hm : 1 ≤ m)
    {s ω : Fin K → ℝ} (hs : ∀ k, 0 ≤ s k) (hω : ∀ k, 0 ≤ ω k) :
    0 ≤ rankReliabilityLoss m s ω ∧ rankReliabilityLoss m s ω ≤ 1 := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hterm_le : ∀ k : Fin K, (s k / (s k + ω k)) ^ 2 ≤ 1 := by
    intro k
    by_cases hden : s k + ω k = 0
    · simp [hden]
    · have hpos : 0 < s k + ω k := lt_of_le_of_ne (add_nonneg (hs k) (hω k)) (Ne.symm hden)
      have h1 : s k / (s k + ω k) ≤ 1 := (div_le_one hpos).mpr (by linarith [hω k])
      have h0 : 0 ≤ s k / (s k + ω k) := div_nonneg (hs k) (le_of_lt hpos)
      nlinarith
  unfold rankReliabilityLoss
  constructor
  · have hsum_le : ∑ k : Fin K, (s k / (s k + ω k)) ^ 2 ≤ (m : ℝ) := by
      calc
        ∑ k : Fin K, (s k / (s k + ω k)) ^ 2 ≤ ∑ _k : Fin K, (1 : ℝ) :=
          Finset.sum_le_sum fun k _ => hterm_le k
        _ = (K : ℝ) := by simp
        _ ≤ (m : ℝ) := by exact_mod_cast hKm
    have hdiv : (∑ k : Fin K, (s k / (s k + ω k)) ^ 2) / (m : ℝ) ≤ 1 :=
      (div_le_one hm_pos).mpr hsum_le
    linarith
  · have hsum_nonneg : 0 ≤ ∑ k : Fin K, (s k / (s k + ω k)) ^ 2 :=
      Finset.sum_nonneg fun k _ => sq_nonneg _
    have hdiv : 0 ≤ (∑ k : Fin K, (s k / (s k + ω k)) ^ 2) / (m : ℝ) :=
      div_nonneg hsum_nonneg (le_of_lt hm_pos)
    linarith

/-- Per-mode derivatives of `-(s / (s + ω))^2` for `CrossFitReliabilityLoss(weighting="rank")`:
1. In signal `s`: `-2 s ω / (s + ω)^3 ≤ 0` ALWAYS (zero winner-take-all suppression!).
2. In noise `ω`: `+2 s^2 / (s + ω)^3 ≥ 0`, vanishing quadratically in `s` at `s = 0`! -/
theorem rank_reliability_hasDerivAt_s {s ω : ℝ} (hs : 0 ≤ s) (hω : 0 < ω) :
    HasDerivAt (fun x => -((x / (x + ω)) ^ 2)) (-(2 * s * ω / (s + ω) ^ 3)) s := by
  have hden : s + ω ≠ 0 := ne_of_gt (by linarith)
  have h1 : HasDerivAt (fun x => x + ω) 1 s := (hasDerivAt_id s).add_const ω
  have h2 := (hasDerivAt_id s).fun_div h1 hden
  have h3 := (h2.fun_pow 2).fun_neg
  convert h3 using 1
  simp only [id_eq]
  norm_num
  field_simp [hden]

theorem rank_reliability_nonpos_s_deriv {s ω : ℝ} (hs : 0 ≤ s) (hω : 0 < ω) :
    -(2 * s * ω / (s + ω) ^ 3) ≤ 0 := by
  have hpos : 0 < s + ω := by linarith
  have hfrac : 0 ≤ 2 * s * ω / (s + ω) ^ 3 :=
    div_nonneg (by positivity) (pow_nonneg (le_of_lt hpos) 3)
  linarith

theorem rank_reliability_hasDerivAt_omega {s ω : ℝ} (hs : 0 ≤ s) (hω : 0 < ω) :
    HasDerivAt (fun w => -((s / (s + w)) ^ 2)) (2 * s ^ 2 / (s + ω) ^ 3) ω := by
  have hden : s + ω ≠ 0 := ne_of_gt (by linarith)
  have h1 : HasDerivAt (fun w => s + w) 1 ω := (hasDerivAt_id ω).const_add s
  have h2 := (hasDerivAt_const ω s).fun_div h1 hden
  have h3 := (h2.fun_pow 2).fun_neg
  convert h3 using 1
  norm_num
  field_simp [hden]

theorem rank_reliability_zero_nuis_grad {ω : ℝ} (hω : 0 < ω) :
    HasDerivAt (fun w => -(((0 : ℝ) / (0 + w)) ^ 2)) 0 ω := by
  simpa using rank_reliability_hasDerivAt_omega (s := 0) le_rfl hω

/-- Rank-normalized nuclear bound validating `min(d_inv, B - 1)` in `SplitSoftNSRLoss`:
for `m ≥ 1` active eigenvalues `λ_i ≥ 0` with `∑ λ_i ≤ t` and `t > 0`,
`(∑ √λ_i) / √(m * t) ≤ 1`. -/
theorem rank_normalized_nuclear_bound {m : ℕ} (hm : 1 ≤ m) {lam : Fin m → ℝ} {t : ℝ}
    (hlam : ∀ i, 0 ≤ lam i) (ht_ge : ∑ i : Fin m, lam i ≤ t) (ht_pos : 0 < t) :
    (∑ i : Fin m, Real.sqrt (lam i)) / Real.sqrt ((m : ℝ) * t) ≤ 1 := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hmt_pos : 0 < (m : ℝ) * t := mul_pos hm_pos ht_pos
  have hsqrt_pos : 0 < Real.sqrt ((m : ℝ) * t) := Real.sqrt_pos.mpr hmt_pos
  rw [div_le_one hsqrt_pos]
  have hsq : (∑ i : Fin m, Real.sqrt (lam i)) ^ 2 ≤ (m : ℝ) * t := by
    calc
      (∑ i : Fin m, Real.sqrt (lam i)) ^ 2
          ≤ (m : ℝ) * ∑ i : Fin m, (Real.sqrt (lam i)) ^ 2 :=
        sq_sum_le_card_mul_sum_sq (fun i => Real.sqrt (lam i))
      _ = (m : ℝ) * ∑ i : Fin m, lam i := by
        congr 1
        exact Finset.sum_congr rfl fun i _ => Real.sq_sqrt (hlam i)
      _ ≤ (m : ℝ) * t := mul_le_mul_of_nonneg_left ht_ge (le_of_lt hm_pos)
  have hnonneg : 0 ≤ ∑ i : Fin m, Real.sqrt (lam i) :=
    Finset.sum_nonneg fun i _ => Real.sqrt_nonneg _
  rw [← Real.sqrt_sq hnonneg]
  exact Real.sqrt_le_sqrt hsq

end StableSSL.ProjectorFree
