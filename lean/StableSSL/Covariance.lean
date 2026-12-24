module

public import StableSSL.Common
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Shared cluster shrinkage and covariance objectives in losses/covariance_snr.py. -/
open Finset Matrix

@[expose] public noncomputable section

namespace StableSSL.Covariance

variable {B D : ℕ}

abbrev Mat (D : ℕ) := Matrix (Fin D) (Fin D) ℝ

/-- Use residuals with divisor V−1, stacked residuals with B(V−1), or centered centroids with B. -/
def scatter (X : Matrix (Fin B) (Fin D) ℝ) (d : ℝ) : Mat D := d⁻¹ • (Xᵀ * X)

theorem scatter_psd (X : Matrix (Fin B) (Fin D) ℝ) {d : ℝ} (hd : 0 < d) :
    (scatter X d).PosSemidef := by
  simpa only [scatter, conjTranspose_eq_transpose_of_trivial] using
    (posSemidef_conjTranspose_mul_self X).smul (inv_nonneg.mpr hd.le)

theorem scatter_gram (X : Matrix (Fin B) (Fin D) ℝ) (d : ℝ) :
    frobSq (scatter X d) = frobSq (X * Xᵀ) / d ^ 2 := by
  rw [scatter, frobSq_smul, gram_frobSq, inv_pow, div_eq_inv_mul]

/-- Squared distance to the isotropic shrinkage target. -/
theorem lw_delta (W : Mat D) (hd : 0 < D) :
    let μ := W.trace / D
    frobSq W - D * μ ^ 2 = frobSq (W - μ • 1) := by
  simp only [frobSq_trace, transpose_sub, transpose_smul, transpose_one, Matrix.sub_mul,
    Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, mul_one, one_mul, trace_sub,
    trace_smul, trace_transpose, trace_one, Fintype.card_fin, smul_eq_mul]
  field_simp
  ring

/-- The numerator of the cluster dispersion is a mean squared deviation. -/
theorem lw_dispersion (X : Fin B → Mat D) (hb : 0 < B) :
    let W := (B : ℝ)⁻¹ • ∑ b, X b
    (∑ b, frobSq (X b)) / B - frobSq W = (∑ b, frobSq (X b - W)) / B := by
  have avg (Y : Fin B → Mat D) : (∑ b, frobSq (Y b)) / B =
      ∑ i, ∑ j, (∑ b, Y b i j ^ 2) / B := by
    unfold frobSq
    rw [sum_comm, sum_div]
    exact sum_congr rfl fun i _ => by rw [sum_comm, sum_div]
  intro W
  rw [avg, avg (fun b => X b - W), frobSq, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun j _ => ?_
  simpa only [W, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, Matrix.sum_apply,
    div_eq_inv_mul, sub_zero] using sub_eq_of_eq_add (mse_anchor (fun b => X b i j) 0 hb)

def noise (W : Mat D) (α ε : ℝ) : Mat D :=
  (1 - α) • W + (α * (W.trace / D)) • 1 + ε • 1

/-- Either shrinkage or jitter can supply the positive isotropic component. -/
theorem noise_posDef {W : Mat D} (hw : W.PosSemidef)
    {α ε : ℝ} (ha : α ≤ 1) (hp : 0 < α * (W.trace / D) + ε) :
    (noise W α ε).PosDef := by
  rw [noise, add_assoc, ← add_smul]
  exact PosDef.posSemidef_add (hw.smul (sub_nonneg.mpr ha)) (PosDef.one.smul hp)

theorem regularized_posDef {W S : Mat D} (hw : W.PosSemidef) (hs : S.PosSemidef)
    {α ε : ℝ} (ha : α ∈ Set.Icc (0 : ℝ) 1) (he : 0 < ε) :
    (noise W α ε).PosDef ∧ (noise W α ε + S).PosDef := by
  have hμ := div_nonneg hw.trace_nonneg (Nat.cast_nonneg (α := ℝ) D)
  have hn := noise_posDef hw ha.2 (add_pos_of_nonneg_of_pos (mul_nonneg ha.1 hμ) he)
  exact ⟨hn, hn.add_posSemidef hs⟩

def mmse (N T : Mat D) : ℝ := trace (T⁻¹ * N) / D

def logDet (N T : Mat D) : ℝ := -Real.log (T.det / N.det) / (2 * D)

/-- The complement of the normalized Pillai trace. -/
theorem pillai (N S : Mat D) (ht : IsUnit (N + S).det) (hd : 0 < D) :
    mmse N (N + S) = 1 - trace ((N + S)⁻¹ * S) / D := by
  have eq := congrArg trace (nonsing_inv_mul _ ht)
  rw [Matrix.mul_add, trace_add, trace_one, Fintype.card_fin] at eq
  rw [mmse, eq_sub_of_add_eq eq, sub_div, div_self (by positivity : (D : ℝ) ≠ 0)]

/-- Pillai centroid-factor identity used by MMSE-LW:
1 - ||R⁻¹ Cᵀ||_F² / (B D) = tr((R Rᵀ)⁻¹ N) / D for R Rᵀ = N + Cᵀ C / B. -/
theorem pillai_factor {C : Matrix (Fin B) (Fin D) ℝ} {N R : Mat D}
    (ht : R * Rᵀ = N + scatter C B) (hr : IsUnit R.det) (hb : 0 < B) (hd : 0 < D) :
    mmse N (N + scatter C B) = 1 - frobSq (R⁻¹ * Cᵀ) / ((B : ℝ) * D) := by
  have hunit : IsUnit (N + scatter C B).det := by
    rw [← ht, det_mul, det_transpose]
    exact hr.mul hr
  have htr : trace ((R * Rᵀ)⁻¹ * (Cᵀ * C)) = frobSq (R⁻¹ * Cᵀ) := by
    rw [frobSq_trace, transpose_mul, transpose_transpose, Matrix.mul_inv_rev,
      transpose_nonsing_inv, Matrix.mul_assoc, trace_mul_comm (Rᵀ)⁻¹]
    simp only [Matrix.mul_assoc]
  rw [pillai N (scatter C B) hunit hd, ← ht, scatter, Matrix.mul_smul, trace_smul, smul_eq_mul,
    htr]
  field_simp [hb.ne', hd.ne']

/-- Population pure-noise level: when S_B = V⁻¹ N (view-noise leakage only),
MMSE equals V / (V + 1) rather than 1. -/
theorem pure_noise_baseline {N : Mat D} (hn : IsUnit N.det) {V : ℕ} (hv : 0 < V) (hd : 0 < D) :
    mmse N (N + (V : ℝ)⁻¹ • N) = (V : ℝ) / ((V : ℝ) + 1) := by
  have hV : (0 : ℝ) < V := by positivity
  have hc : (1 + (V : ℝ)⁻¹) ≠ 0 := by positivity
  have heq : N + (V : ℝ)⁻¹ • N = (1 + (V : ℝ)⁻¹) • N := by
    rw [add_smul, one_smul]
  have hinv : ((1 + (V : ℝ)⁻¹) • N)⁻¹ = (1 + (V : ℝ)⁻¹)⁻¹ • N⁻¹ := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.smul_mul, Matrix.mul_smul, mul_nonsing_inv _ hn, smul_smul, mul_inv_cancel₀ hc,
      one_smul]
  rw [mmse, heq, hinv, Matrix.smul_mul, nonsing_inv_mul _ hn, trace_smul,
    trace_one, Fintype.card_fin, smul_eq_mul]
  field_simp [hV.ne', hd.ne']

theorem mmse_cholesky (L R : Mat D) :
    mmse (L * Lᵀ) (R * Rᵀ) = frobSq (R⁻¹ * L) / D := by
  rw [mmse, frobSq_trace, Matrix.mul_inv_rev, transpose_mul, transpose_nonsing_inv,
    Matrix.mul_assoc, trace_mul_comm (Rᵀ)⁻¹]
  simp only [Matrix.mul_assoc]

private theorem log_factor {L : Mat D} (hl : L.IsLowerTriangular) (hp : ∀ i, 0 < L i i) :
    0 < (L * Lᵀ).det ∧ Real.log (L * Lᵀ).det = 2 * ∑ i, Real.log (L i i) := by
  rw [det_mul, det_transpose, ← sq, det_of_isLowerTriangular _ hl, Real.log_pow,
    Real.log_prod (fun i _ => (hp i).ne')]
  exact ⟨pow_pos (prod_pos fun i _ => hp i) _, by norm_num⟩

theorem logDet_cholesky {L R : Mat D} (hl : L.IsLowerTriangular) (hr : R.IsLowerTriangular)
    (pl : ∀ i, 0 < L i i) (pr : ∀ i, 0 < R i i) :
    logDet (L * Lᵀ) (R * Rᵀ) =
      (∑ i, Real.log (L i i)) / D - (∑ i, Real.log (R i i)) / D := by
  obtain ⟨l, el⟩ := log_factor hl pl
  obtain ⟨r, er⟩ := log_factor hr pr
  rw [logDet, Real.log_div r.ne' l.ne', er, el]
  ring

/-- One dimension suffices to see why the log clamp matters. -/
theorem log_floor {l r c : ℝ} (hl : 0 < l) (hr : l < r) (hc : r ≤ c) :
    Real.log (max l c) - Real.log (max r c) = 0 ∧ Real.log l - Real.log r < 0 := by
  rw [max_eq_right (hr.le.trans hc), max_eq_right hc, sub_self]
  exact ⟨rfl, sub_neg.mpr (Real.log_lt_log hl hr)⟩

/-- Joint changes of coordinates on the *regularized* pair preserve both ratios. -/
theorem congruence (N T P : Mat D) (hp : IsUnit P.det) :
    mmse (P * N * Pᵀ) (P * T * Pᵀ) = mmse N T ∧
    logDet (P * N * Pᵀ) (P * T * Pᵀ) = logDet N T := by
  constructor
  · have ht : IsUnit Pᵀ.det := by rwa [det_transpose]
    simp only [mmse, Matrix.mul_inv_rev, Matrix.mul_assoc, nonsing_inv_mul_cancel_left _ _ hp]
    rw [trace_mul_comm Pᵀ⁻¹]
    simp only [Matrix.mul_assoc, mul_nonsing_inv _ ht, mul_one]
  · simp only [logDet, det_mul, det_transpose, mul_div_mul_right _ _ hp.ne_zero,
      mul_div_mul_left _ _ hp.ne_zero]

theorem no_signal {N : Mat D} (hn : IsUnit N.det) (hd : 0 < D) :
    mmse N N = 1 ∧ logDet N N = 0 := by
  simp [mmse, logDet, nonsing_inv_mul _ hn, div_self hn.ne_zero, hd.ne']

theorem whiten_psd (L : Mat D) {S : Mat D} (hs : S.PosSemidef) :
    (L⁻¹ * S * L⁻¹ᵀ).PosSemidef := by
  simpa only [conjTranspose_eq_transpose_of_trivial] using hs.mul_mul_conjTranspose_same L⁻¹

/-- Keep the same eigenbasis as the signal or noise changes scale. -/
theorem scaled_spectrum {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef)
    {c t : ℝ} (hc : 0 < c) (ht : 0 ≤ t) :
    let N := c • (L * Lᵀ)
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    mmse N (N + t • S) = (∑ i, c / (c + t * γ i)) / D ∧
    logDet N (N + t • S) = -(∑ i, Real.log ((c + t * γ i) / c)) / (2 * D) := by
  intro N γ
  let h := (whiten_psd L hs).isHermitian
  let U : Mat D := h.eigenvectorUnitary
  have hu : U * Uᵀ = 1 := by
    simpa only [U, Unitary.coe_star, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
      using Unitary.coe_mul_star_self h.eigenvectorUnitary
  have hd : L⁻¹ * S * L⁻¹ᵀ = U * diagonal γ * Uᵀ := by
    simpa only [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
      conjTranspose_eq_transpose_of_trivial, RCLike.ofReal_real_eq_id, Function.id_comp]
      using h.spectral_theorem
  let P := L * U
  have hp : IsUnit P.det := by
    rw [det_mul]
    refine hl.mul (isUnit_iff_ne_zero.mpr fun hz => ?_)
    have := congrArg det hu
    simp [det_mul, hz] at this
  have hn : P * (1 : Mat D) * Pᵀ = L * Lᵀ := by
    simp only [P, mul_one, transpose_mul, ← Matrix.mul_assoc, Matrix.mul_assoc L U Uᵀ, hu]
  have hS : P * diagonal γ * Pᵀ = S := by
    have e : L⁻¹ᵀ * Lᵀ = 1 := by rw [← transpose_mul, mul_nonsing_inv _ hl, transpose_one]
    have eq : P * diagonal γ * Pᵀ = L * (U * diagonal γ * Uᵀ) * Lᵀ := by
      simp only [P, transpose_mul, Matrix.mul_assoc]
    rw [eq, ← hd, ← Matrix.mul_assoc, ← Matrix.mul_assoc, mul_nonsing_inv _ hl,
      one_mul, Matrix.mul_assoc, e, mul_one]
  let q := fun i => c + t * γ i
  have pos (i) : 0 < q i := add_pos_of_pos_of_nonneg hc
    (mul_nonneg ht ((whiten_psd L hs).eigenvalues_nonneg i))
  have hi : (diagonal q)⁻¹ = diagonal (fun i => (q i)⁻¹) := by
    apply Matrix.inv_eq_right_inv
    rw [diagonal_mul_diagonal]
    simp [fun i => (pos i).ne']
  have eq : diagonal q = c • (1 : Mat D) + t • diagonal γ := by
    rw [← diagonal_one, ← diagonal_smul, ← diagonal_smul, diagonal_add]
    simp [q]
  have h := congruence (c • 1) (diagonal q) P hp
  have hq : P * diagonal q * Pᵀ = N + t • S := by
    rw [eq, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.smul_mul, hn, hS]
  rw [hq, Matrix.mul_smul, Matrix.smul_mul, hn] at h
  unfold N
  rw [h.1, h.2, mmse, hi, ← diagonal_one, ← diagonal_smul, diagonal_mul_diagonal,
    trace_diagonal, logDet, det_diagonal, det_diagonal, ← Finset.prod_div_distrib,
    Real.log_prod (fun i _ => div_ne_zero (pos i).ne' (by simp [hc.ne']))]
  simp [q, div_eq_inv_mul]

/-- Both losses use the very same eigenvalues of the whitened signal. -/
theorem spectrum {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef) :
    let N := L * Lᵀ
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    mmse N (N + S) = (∑ i, (1 + γ i)⁻¹) / D ∧
    logDet N (N + S) = -(∑ i, Real.log (1 + γ i)) / (2 * D) := by
  simpa using scaled_spectrum hl hs (c := 1) (t := 1) zero_lt_one zero_le_one

theorem bounds {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) :
    let N := L * Lᵀ
    mmse N (N + S) ∈ Set.Ioc (0 : ℝ) 1 ∧ logDet N (N + S) ≤ 0 := by
  let γ := (whiten_psd L hs).isHermitian.eigenvalues
  have h (i) : 1 ≤ 1 + γ i := le_add_of_nonneg_right ((whiten_psd L hs).eigenvalues_nonneg i)
  have d : 0 < (D : ℝ) := by positivity
  have : Nonempty (Fin D) := Fin.pos_iff_nonempty.mp hd
  dsimp only
  rw [(spectrum hl hs).1, (spectrum hl hs).2]
  refine ⟨⟨div_pos (sum_pos (fun i _ => inv_pos.mpr (zero_lt_one.trans_le (h i)))
    univ_nonempty) d, (div_le_one d).mpr ?_⟩, div_nonpos_of_nonpos_of_nonneg
    (neg_nonpos.mpr (sum_nonneg fun i _ => Real.log_nonneg (h i))) (by positivity)⟩
  simpa using sum_le_sum (s := univ) fun i _ => inv_le_one_of_one_le₀ (h i)

end StableSSL.Covariance
