module

public import StableSSL.Gradients
public import StableSSL.VISReg
public import StableSSL.Woodbury
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Limits of cluster shrinkage for the covariance losses. -/
open Matrix Finset Real Filter Topology

@[expose] public noncomputable section

namespace StableSSL.Covariance

variable {B V D : ℕ} {L S : Mat D}

/-- On the regular branch, clipping the dispersion ratio can still give zero. -/
theorem lw_zero_iff (X : Fin B → Mat D) (hb : 1 < B) {δsq : ℝ} (hδ : 0 < δsq) :
    let W := (B : ℝ)⁻¹ • ∑ b, X b
    let disp := max 0 ((∑ b, frobSq (X b)) / B - frobSq W) / (B - 1 : ℝ)
    min 1 (max 0 (disp / δsq)) = 0 ↔ ∀ b, X b = W := by
  intro W disp
  have hp : 0 < (B : ℝ) - 1 := sub_pos.mpr (by exact_mod_cast hb)
  have hn (A : Mat D) : 0 ≤ frobSq A :=
    sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have hz (A : Mat D) : frobSq A = 0 ↔ A = 0 := by
    rw [frobSq_trace, trace_mul_comm, ← conjTranspose_eq_transpose_of_trivial,
      (posSemidef_conjTranspose_mul_self A).trace_eq_zero_iff, conjTranspose_mul_self_eq_zero]
  have hd : 0 ≤ (∑ b, frobSq (X b - W)) / B :=
    div_nonneg (sum_nonneg fun _ _ => hn _) (by positivity)
  unfold disp W
  rw [lw_dispersion X (by omega), max_eq_right hd,
    max_eq_right (div_nonneg (div_nonneg hd hp.le) hδ.le)]
  have hB : (B : ℝ) ≠ 0 := by positivity
  have clip (x : ℝ) : min 1 x = 0 ↔ x = 0 := by
    rw [min_eq_iff]
    simp only [one_ne_zero, false_and, false_or]
    exact and_iff_left_of_imp fun hx => hx ▸ zero_le_one
  simp [clip, div_eq_zero_iff, hB, hp.ne', hδ.ne',
    sum_eq_zero_iff_of_nonneg (fun _ _ => hn _), hz, sub_eq_zero, W]

private theorem inactive_mass (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) :
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    (∑ i, if γ i = 0 then (1 : ℝ) else 0) / D = 1 - S.rank / (D : ℝ) := by
  intro γ
  have h : IsUnit L⁻¹.det := by simp [det_nonsing_inv, isUnit_iff_ne_zero, hl.ne_zero]
  have count : #{i | γ i = 0} = #{i | ¬ γ i ≠ 0} := by simp
  rw [sum_boole, count, ← Fintype.card_subtype, Fintype.card_subtype_compl (fun i => γ i ≠ 0),
    Fintype.card_fin, ← (whiten_psd L hs).isHermitian.rank_eq_card_non_zero_eigs,
    rank_mul_eq_left_of_isUnit_det _ _ (by rwa [det_transpose]),
    rank_mul_eq_right_of_isUnit_det _ _ h, Nat.cast_sub S.rank_le_height, sub_div,
    div_self (by positivity : (D : ℝ) ≠ 0)]

theorem mmse_rank_floor (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) :
    let N := L * Lᵀ
    1 - S.rank / (D : ℝ) ≤ mmse N (N + S) := by
  dsimp only
  rw [(spectrum hl hs).1, ← inactive_mass hl hs hd]
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (by positivity)
  have := (whiten_psd L hs).eigenvalues_nonneg i
  split
  · next h => simp [h]
  · positivity

theorem centroid_rank (M : Matrix (Fin (B + 1)) (Fin D) ℝ) :
    (scatter (center M) (B + 1 : ℝ)).rank ≤ B := by
  rw [← contrast_scatter M (by positivity), rank_transpose_mul_self]
  exact Matrix.rank_le_height _

/-- With identical views per object, only jitter remains, even at full shrinkage. -/
theorem zero_noise_limits (hs : S.PosSemidef) (hd : 0 < D) (α : ℝ) :
    let N := fun ε => noise (0 : Mat D) α ε
    Tendsto (fun ε => mmse (N ε) (N ε + S)) (𝓝[>] 0) (𝓝 (1 - S.rank / (D : ℝ))) ∧
    (0 < S.rank → Tendsto (fun ε => logDet (N ε) (N ε + S)) (𝓝[>] 0) atBot) := by
  intro N
  have hl : IsUnit (1 : Mat D).det := by simp
  let γ := (whiten_psd (1 : Mat D) hs).isHermitian.eigenvalues
  constructor
  · rw [← inactive_mass hl hs hd]
    have hm (i) : Tendsto (fun ε : ℝ => ε / (ε + γ i)) (𝓝[>] 0)
        (𝓝 (if γ i = 0 then 1 else 0)) := by
      by_cases h : γ i = 0
      · simp only [h, ite_true, add_zero]
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [self_mem_nhdsWithin] with ε he
        exact (div_self (show 0 < ε from he).ne').symm
      · have he : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
        simpa [h, Pi.div_def] using he.div (he.add_const (γ i)) (by simpa using h)
    refine ((tendsto_finsetSum univ fun i _ => hm i).div_const (D : ℝ)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with ε he
    simpa [N, noise, γ] using
      (scaled_spectrum hl hs (show 0 < ε from he) zero_le_one).1.symm
  · intro hr
    simpa [N, noise, add_comm S] using
      logDet_diverges (W := 0) PosSemidef.zero hs (by simpa using hr) hd

/-- Shift all views of each object together. Residuals (hence shrinkage and noise
on a fixed jitter branch) stay fixed while centroid scatter scales quadratically. -/
theorem scale_centroids (Z : Fin B → Matrix (Fin V) (Fin D) ℝ) (hb : 0 < B) (hv : 0 < V)
    (a : ℝ) :
    let M := of fun b => meanRow (Z b)
    let Y := fun b => of fun v j => Z b v j + (a - 1) * center M b j
    let M' := of fun b => meanRow (Y b)
    (∀ b, center (Y b) = center (Z b)) ∧
      scatter (center M') B = a ^ 2 • scatter (center M) B := by
  intro M Y M'
  have hm (b j) : meanRow (Y b) j = meanRow (Z b) j + (a - 1) * center M b j := by
    simp only [meanRow, Y, of_apply, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp
  have havg (j) : meanRow M' j = meanRow M j := by
    rw [meanRow, meanRow]
    simp only [M', of_apply, hm, sum_add_distrib, ← Finset.mul_sum,
      VISReg.centered M j hb, mul_zero, add_zero]
    rfl
  constructor
  · intro b
    ext v j
    change Y b v j - meanRow (Y b) j = Z b v j - meanRow (Z b) j
    rw [hm, show Y b v j = Z b v j + (a - 1) * center M b j from rfl]
    ring
  · have hc : center M' = a • center M := by
      ext b j
      change meanRow (Y b) j - meanRow M' j = a * center M b j
      rw [hm, havg]
      simp only [center, M, of_apply]
      ring
    rw [hc, scatter, scatter, transpose_smul, Matrix.smul_mul, Matrix.mul_smul,
      ← smul_assoc a a, smul_eq_mul, sq, smul_comm]

/-- Slopes along the centroid expansion, including repeated eigenvalues. -/
theorem centroid_slopes (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) :
    let N := L * Lᵀ
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    HasDerivAt (fun a : ℝ => mmse N (N + a ^ 2 • S))
      (-(∑ i, 2 * γ i / (1 + γ i) ^ 2) / D) 1 ∧
    HasDerivAt (fun a : ℝ => logDet N (N + a ^ 2 • S)) (mmse N (N + S) - 1) 1 := by
  intro N γ
  have spec (a : ℝ) :
      mmse N (N + a ^ 2 • S) = (∑ i, (1 + a ^ 2 * γ i)⁻¹) / D ∧
      logDet N (N + a ^ 2 • S) = -(∑ i, log (1 + a ^ 2 * γ i)) / (2 * D) := by
    simpa [N, γ] using scaled_spectrum hl hs zero_lt_one (sq_nonneg a)
  have h (i) : HasDerivAt (fun a : ℝ => 1 + a ^ 2 * γ i) (2 * γ i) 1 := by
    simpa using ((((hasDerivAt_id' (1 : ℝ)).fun_pow 2).mul_const (γ i)).const_add 1)
  have hp (i) : 0 < 1 + γ i :=
    add_pos_of_pos_of_nonneg zero_lt_one ((whiten_psd L hs).eigenvalues_nonneg i)
  have hn (i) : 1 + (1 : ℝ) ^ 2 * γ i ≠ 0 := by simpa using (hp i).ne'
  constructor
  · simp_rw [fun a => (spec a).1]
    simpa [neg_div, sum_neg_distrib] using
      (HasDerivAt.fun_sum (u := univ) fun i _ => (h i).inv (hn i)).div_const (D : ℝ)
  · simp_rw [fun a => (spec a).2]
    convert (HasDerivAt.fun_sum (u := univ) fun i _ => (h i).log (hn i)).neg.div_const
      (2 * D : ℝ) using 1
    rw [(spectrum hl hs).1]
    simp only [one_pow, one_mul]
    field_simp
    rw [show (D : ℝ) = ∑ _ : Fin D, (1 : ℝ) by simp, ← sum_sub_distrib,
      Finset.sum_mul, ← sum_neg_distrib]
    refine sum_congr rfl fun i _ => ?_
    change (1 / (1 + γ i) - 1) * 2 = -(2 * γ i / (1 + γ i))
    have := hp i
    field_simp
    ring

/-- Nonzero signal gives a strict descent direction for both objectives. -/
theorem centroid_descent (hl : IsUnit L.det) (hs : S.PosSemidef) (hd : 0 < D) (hne : S ≠ 0) :
    let N := L * Lᵀ
    deriv (fun a : ℝ => mmse N (N + a ^ 2 • S)) 1 < 0 ∧
    deriv (fun a : ℝ => logDet N (N + a ^ 2 • S)) 1 < 0 := by
  intro N
  let γ := (whiten_psd L hs).isHermitian.eigenvalues
  have hg (i) : 0 ≤ γ i := (whiten_psd L hs).eigenvalues_nonneg i
  obtain ⟨i, hi⟩ : ∃ i, 0 < γ i := by
    by_contra! h
    have hz := (whiten_psd L hs).trace_eq_zero_iff.mp (by
      rw [(whiten_psd L hs).isHermitian.trace_eq_sum_eigenvalues]
      exact sum_eq_zero fun i _ => by simpa using (le_antisymm (h i) (hg i)))
    have ht : L⁻¹ᵀ * Lᵀ = 1 := by rw [← transpose_mul, mul_nonsing_inv _ hl, transpose_one]
    have eq := congrArg (fun A => L * A * Lᵀ) hz
    apply hne
    simpa only [← Matrix.mul_assoc, mul_nonsing_inv _ hl, one_mul, Matrix.mul_zero,
      Matrix.zero_mul, Matrix.mul_assoc S, ht, mul_one] using eq
  obtain ⟨hm, ht⟩ := centroid_slopes hl hs hd
  rw [hm.deriv, ht.deriv, sub_neg, (spectrum hl hs).1]
  constructor
  · refine div_neg_of_neg_of_pos (neg_neg_of_pos (sum_pos' ?_ ⟨i, mem_univ _, ?_⟩)) (by positivity)
    · intro j _
      exact div_nonneg (mul_nonneg (by norm_num) (hg j)) (sq_nonneg _)
    · change 0 < 2 * γ i / (1 + γ i) ^ 2
      positivity
  · rw [div_lt_one (by positivity : 0 < (D : ℝ))]
    have h (j) := inv_le_one_of_one_le₀ (le_add_of_nonneg_right (a := (1 : ℝ)) (hg j))
    simpa [γ] using sum_lt_sum (s := univ) (fun j _ => h j)
      ⟨i, mem_univ _, inv_lt_one_of_one_lt₀ (lt_add_of_pos_right 1 hi)⟩

/-- At zero centered centroids the first variation vanishes along every smooth path. -/
theorem coincident_slopes {N : ℝ → Mat D} {C : ℝ → Matrix (Fin B) (Fin D) ℝ}
    {P : Mat D} {U : Matrix (Fin B) (Fin D) ℝ} {t : ℝ}
    (hn : ∀ i j, HasDerivAt (fun a => N a i j) (P i j) t)
    (hc : ∀ i j, HasDerivAt (fun a => C a i j) (U i j) t)
    (hN : (N t).det ≠ 0) (hz : C t = 0) :
    let T := fun a => N a + scatter (C a) B
    HasDerivAt (fun a => mmse (N a) (T a)) 0 t ∧
    HasDerivAt (fun a => logDet (N a) (T a)) 0 t := by
  intro T
  refine no_signal_slope hn (fun i j => ?_) hN (by simp [T, hz, scatter])
  simpa [T, Matrix.add_apply] using (hn i j).fun_add (zero_scatter_slope hc hz B i j)

theorem scatter_zero_iff (C : Matrix (Fin B) (Fin D) ℝ) (hb : 0 < B) :
    scatter C B = 0 ↔ C = 0 := by
  rw [scatter, ← conjTranspose_eq_transpose_of_trivial, smul_eq_zero,
    conjTranspose_mul_self_eq_zero]
  simp [hb.ne']

/-- Per-mode magnitudes of the expansion slopes, omitting fixed factors. -/
theorem high_snr :
    Tendsto (fun g : ℝ => g / (1 + g) ^ 2) atTop (𝓝 0) ∧
    Tendsto (fun g : ℝ => g / (1 + g)) atTop (𝓝 1) := by
  have h : Tendsto (fun g : ℝ => (1 + g)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left _ 1 tendsto_id)
  have ht : Tendsto (fun g : ℝ => g / (1 + g)) atTop (𝓝 1) := by
    refine (show Tendsto (fun g : ℝ => 1 - (1 + g)⁻¹) atTop (𝓝 1) by
      simpa using h.const_sub 1).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with g hg
    field_simp
    ring
  refine ⟨?_, ht⟩
  simpa [Pi.mul_def, sq, div_eq_mul_inv, mul_assoc] using ht.mul h

end StableSSL.Covariance
