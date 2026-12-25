module

public import StableSSL.Covariance
public import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Unshrunk covariance losses on normalized Helmert contrasts in losses/covariance_snr.py. -/
open Matrix Finset Filter Topology

@[expose] public noncomputable section

namespace StableSSL.Covariance

variable {m n : Type} [Fintype m] [DecidableEq n]
variable {w b D : ℕ} {ε : ℝ}

/-- A positive ridge makes the Gram matrix invertible for every rank. -/
private theorem gram_posDef (R : Matrix m n ℝ) (he : 0 < ε) :
    (Rᵀ * R + ε • (1 : Matrix n n ℝ)).PosDef := by
  have h : (Rᵀ * R).PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self R
  exact PosDef.posSemidef_add h (PosDef.one.smul he)

/-- Ridge Woodbury, multiplied by ε to expose the residual in the row space. -/
theorem woodbury [Fintype n] [DecidableEq m] (R : Matrix m n ℝ) (he : 0 < ε) :
    R * (Rᵀ * R + ε • (1 : Matrix n n ℝ))⁻¹ * Rᵀ =
      1 - ε • (R * Rᵀ + ε • (1 : Matrix m m ℝ))⁻¹ := by
  let G := R * Rᵀ + ε • (1 : Matrix m m ℝ)
  let T := Rᵀ * R + ε • (1 : Matrix n n ℝ)
  have hg : IsUnit G.det := by
    simpa only [transpose_transpose] using (isUnit_iff_isUnit_det _).mp (gram_posDef Rᵀ he).isUnit
  have ht := (isUnit_iff_isUnit_det _).mp (gram_posDef R he).isUnit
  have push : R * T⁻¹ = G⁻¹ * R := by
    have h : G * R = R * T := by
      simp only [G, T, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc,
        Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one]
    rw [← nonsing_inv_mul_cancel_left G (R * T⁻¹) hg, ← Matrix.mul_assoc G R, h,
      mul_nonsing_inv_cancel_right _ _ ht]
  change R * T⁻¹ * Rᵀ = 1 - ε • G⁻¹
  rw [push, Matrix.mul_assoc, eq_sub_iff_add_eq]
  simpa only [G, Matrix.mul_add, Matrix.mul_smul, mul_one] using nonsing_inv_mul G hg

variable (X : Matrix (Fin w) (Fin D) ℝ) (Y : Matrix (Fin b) (Fin D) ℝ)

/-- X contains B(V−1) normalized within-object contrasts, Y the B−1 between-object rows. -/
theorem rank_bounds :
    (Xᵀ * X).rank ≤ w ∧ (Yᵀ * Y).rank ≤ b ∧
    (Xᵀ * X + Yᵀ * Y).rank = (fromRows X Y).rank ∧
    X.rank ≤ (fromRows X Y).rank ∧ (fromRows X Y).rank ≤ X.rank + b := by
  let P := fromCols (1 : Mat w) (0 : Matrix (Fin w) (Fin b) ℝ)
  have hp : P.rank = w := by
    simpa [P, transpose_fromCols, fromCols_mul_fromRows] using (rank_self_mul_transpose P).symm
  have px : P * fromRows X Y = X := by simp [P, fromCols_mul_fromRows]
  have low := rank_mul_le_right P (fromRows X Y)
  have high := rank_mul_ge P (fromRows X Y)
  rw [px] at low
  rw [hp, px, Fintype.card_sum, Fintype.card_fin, Fintype.card_fin] at high
  rw [rank_transpose_mul_self, rank_transpose_mul_self]
  refine ⟨X.rank_le_height, Y.rank_le_height, ?_, low, by omega⟩
  rw [← rank_transpose_mul_self (fromRows X Y), transpose_fromRows, fromCols_mul_fromRows]

theorem full_rank_gain (hr : (fromRows X Y).rank = w + b) :
    (Xᵀ * X + Yᵀ * Y).rank = (Xᵀ * X).rank + b := by
  obtain ⟨_, _, ht, _, h⟩ := rank_bounds X Y
  rw [ht, rank_transpose_mul_self]
  have := X.rank_le_height
  omega

/-- Exact reduced trace used by _unshrunk_mmse_woodbury, even for dependent rows. -/
theorem mmse_woodbury (he : 0 < ε) (hd : 0 < D) :
    let R := fromRows X Y
    let N := Xᵀ * X + ε • (1 : Mat D)
    mmse N (N + Yᵀ * Y) = 1 - (b : ℝ) / D +
      ε / D * trace ((R * Rᵀ + ε • 1)⁻¹).toBlocks₂₂ := by
  intro R N
  have h : N + Yᵀ * Y = Rᵀ * R + ε • 1 := by
    rw [show R = fromRows X Y from rfl, transpose_fromRows, fromCols_mul_fromRows]
    exact add_right_comm _ _ _
  have hb := congrArg toBlocks₂₂ (woodbury R he)
  have block (A : Mat D) : (R * A * Rᵀ).toBlocks₂₂ = Y * A * Yᵀ := by
    rw [show R = fromRows X Y from rfl, transpose_fromRows, fromRows_mul, fromRows_mul_fromCols,
      toBlocks_fromBlocks₂₂]
  have sub (A : Matrix (Fin w ⊕ Fin b) (Fin w ⊕ Fin b) ℝ) :
      (1 - ε • A).toBlocks₂₂ = 1 - ε • A.toBlocks₂₂ := by
    ext i j
    simp [toBlocks₂₂, Matrix.one_apply]
  rw [block, sub] at hb
  have ht := (isUnit_iff_isUnit_det _).mp (gram_posDef R he).isUnit
  rw [pillai _ _ (h.symm ▸ ht) hd, h, trace_mul_cycle',
    ← Matrix.mul_assoc, hb, trace_sub, trace_one, Fintype.card_fin, trace_smul, smul_eq_mul]
  ring

/-- Row-space trace and Frobenius norms match column-space Sigma_W = Xᵀ * X without forming D x D. -/
theorem row_space_lw_stats :
    trace (Xᵀ * X) = frobSq X ∧ frobSq (Xᵀ * X) = frobSq (X * Xᵀ) := by
  refine ⟨?_, (gram_frobSq X).symm⟩
  rw [frobSq_trace, trace_mul_comm]

/-- Exact shrunk Woodbury identity used by _shrunk_mmse_woodbury for 0 <= alpha <= 1. -/
theorem mmse_shrunk_woodbury {α : ℝ} (ha : α ≤ 1)
    (hβ : 0 < α * ((Xᵀ * X).trace / D) + ε) (hd : 0 < D) :
    let β := α * ((Xᵀ * X).trace / D) + ε
    let R := fromRows (Real.sqrt (1 - α) • X) Y
    let N := noise (Xᵀ * X) α ε
    mmse N (N + Yᵀ * Y) = 1 - (b : ℝ) / D +
      β / D * trace ((R * Rᵀ + β • 1)⁻¹).toBlocks₂₂ := by
  intro β R N
  have hN : N = (Real.sqrt (1 - α) • X)ᵀ * (Real.sqrt (1 - α) • X) + β • (1 : Mat D) := by
    dsimp only [N, noise, β]
    rw [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
      Real.mul_self_sqrt (sub_nonneg.mpr ha), add_assoc, ← add_smul]
  rw [hN]
  exact mmse_woodbury (Real.sqrt (1 - α) • X) Y hβ hd

/-- At full shrinkage (alpha = 1), R reduces to Y alone and only a (B - 1) x (B - 1) solve is needed. -/
theorem mmse_shrunk_woodbury_full_shrink
    (hβ : 0 < (Xᵀ * X).trace / D + ε) (hd : 0 < D) :
    let β := (Xᵀ * X).trace / D + ε
    let N := noise (Xᵀ * X) 1 ε
    mmse N (N + Yᵀ * Y) = 1 - (b : ℝ) / D +
      β / D * trace ((Y * Yᵀ + β • (1 : Matrix (Fin b) (Fin b) ℝ))⁻¹) := by
  intro β N
  have hN : N = β • (1 : Mat D) := by
    simp [N, noise, β, add_smul]
  have hT : N + Yᵀ * Y = Yᵀ * Y + β • (1 : Mat D) := by rw [hN, add_comm]
  have ht := (isUnit_iff_isUnit_det _).mp (gram_posDef Y hβ).isUnit
  have hw := woodbury Y hβ
  rw [pillai _ _ (hT.symm ▸ ht) hd, hT, trace_mul_cycle', ← Matrix.mul_assoc, hw,
    trace_sub, trace_one, Fintype.card_fin, trace_smul, smul_eq_mul]
  ring

/-- The last b columns of the inverse Cholesky factor are the solves against [0; I]. -/
theorem block_solve (L : Matrix (Fin w ⊕ Fin b) (Fin w ⊕ Fin b) ℝ) :
    trace ((L * Lᵀ)⁻¹).toBlocks₂₂ = ∑ j : Fin b, ∑ i, (L⁻¹ i (Sum.inr j)) ^ 2 := by
  rw [Matrix.mul_inv_rev, ← transpose_nonsing_inv]
  simp [trace, toBlocks₂₂, Matrix.mul_apply, sq]

/-- At positive jitter the limiting constant is a strict lower bound before rounding. -/
theorem mmse_floor (he : 0 < ε) (hd : 0 < D) (hb : 0 < b) :
    let N := Xᵀ * X + ε • (1 : Mat D)
    1 - (b : ℝ) / D < mmse N (N + Yᵀ * Y) := by
  have : Nonempty (Fin b) := Fin.pos_iff_nonempty.mp hb
  have hg := gram_posDef (fromRows X Y)ᵀ he
  rw [transpose_transpose] at hg
  dsimp only
  rw [mmse_woodbury X Y he hd]
  exact lt_add_of_pos_right _ (mul_pos (by positivity) (hg.inv.submatrix Sum.inr_injective).trace_pos)

/-- Full row rank makes the inverse in the correction continuous down to zero. -/
theorem mmse_limit (hr : (fromRows X Y).rank = w + b) (hd : 0 < D) :
    Tendsto (fun ε : ℝ =>
      let N := Xᵀ * X + ε • (1 : Mat D)
      mmse N (N + Yᵀ * Y)) (𝓝[>] 0) (𝓝 (1 - (b : ℝ) / D)) := by
  let R := fromRows X Y
  let G := R * Rᵀ
  have hg : IsUnit G.det := by
    rw [← isUnit_iff_isUnit_det, ← mulVec_surjective_iff_isUnit,
      mulVec_surjective_iff_rank_eq_card, rank_self_mul_transpose, Fintype.card_sum,
      Fintype.card_fin, Fintype.card_fin]
    exact hr
  have hi := continuousAt_matrix_inv G (by
    rw [Ring.inverse_eq_inv']
    exact continuousAt_inv₀ hg.ne_zero)
  have ht : Continuous (fun A : Matrix (Fin w ⊕ Fin b) (Fin w ⊕ Fin b) ℝ =>
      trace A.toBlocks₂₂) :=
    (continuous_id.matrix_submatrix Sum.inr Sum.inr).matrix_trace
  have he : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have h : Tendsto (fun ε : ℝ => G + ε • 1) (𝓝[>] 0) (𝓝 G) := by
    simpa using (tendsto_const_nhds (x := G)).add
      (he.smul (tendsto_const_nhds (x := (1 : Matrix (Fin w ⊕ Fin b) (Fin w ⊕ Fin b) ℝ))))
  have hinv := ht.continuousAt.tendsto.comp (hi.tendsto.comp h)
  have hz : Tendsto (fun ε : ℝ => ε / D) (𝓝[>] 0) (𝓝 0) := by
    simpa using he.div_const (D : ℝ)
  have lim := (tendsto_const_nhds (x := 1 - (b : ℝ) / D)).add (hz.mul hinv)
  rw [zero_mul, add_zero] at lim
  exact lim.congr' (eventually_mem_nhdsWithin.mono fun ε he => (mmse_woodbury X Y he hd).symm)

private theorem det_shift {A : Mat D} (h : A.IsHermitian) (ε : ℝ) :
    (A + ε • 1).det = ∏ i, (h.eigenvalues i + ε) := by
  have eq := eval_charpoly A (-ε)
  rw [h.charpoly_eq, Polynomial.eval_prod, scalar_apply,
    show (diagonal fun _ : Fin D => -ε) = -(ε • (1 : Mat D)) by
      rw [← neg_smul, ← diagonal_one, ← diagonal_smul]; simp] at eq
  apply mul_left_cancel₀ (show (-1 : ℝ) ^ D ≠ 0 by positivity)
  have neg (x : ℝ) : -ε - x = -(x + ε) := by ring
  simp only [Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C, RCLike.ofReal_real_eq_id,
    id_eq, neg, prod_neg, card_univ, Fintype.card_fin, neg_sub_left, det_neg] at eq
  exact eq.symm

/-- The log contribution from the nonzero eigenvalues of the unregularized matrix. -/
def regularLog {A : Mat D} (h : A.PosSemidef) (ε : ℝ) : ℝ :=
  ∑ i with h.isHermitian.eigenvalues i ≠ 0, Real.log (h.isHermitian.eigenvalues i + ε)

private theorem regularLog_limit {A : Mat D} (h : A.PosSemidef) :
    Tendsto (regularLog h) (𝓝[>] 0) (𝓝 (regularLog h 0)) := by
  have he : Tendsto (fun ε : ℝ => ε) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  unfold regularLog
  exact tendsto_finsetSum _ fun i hi =>
    (tendsto_const_nhds.add he).log (by simpa using (mem_filter.mp hi).2)

private theorem log_shift {A : Mat D} (h : A.PosSemidef) (he : 0 < ε) :
    Real.log (A + ε • 1).det = regularLog h ε + (D - (A.rank : ℝ)) * Real.log ε := by
  let ev := h.isHermitian.eigenvalues
  have ht : A.rank ≤ D := A.rank_le_height
  have count : #{i | ¬ ev i ≠ 0} = D - A.rank := by
    rw [← Fintype.card_subtype, Fintype.card_subtype_compl (fun i => ev i ≠ 0),
      Fintype.card_fin, h.isHermitian.rank_eq_card_non_zero_eigs]
  rw [det_shift h.isHermitian, Real.log_prod (fun i _ =>
    (add_pos_of_nonneg_of_pos (h.eigenvalues_nonneg i) he).ne'),
    ← sum_filter_add_sum_filter_not univ (fun i => ev i ≠ 0)]
  congr 1
  rw [← Nat.cast_sub ht, ← count, ← nsmul_eq_mul, ← sum_const]
  refine sum_congr rfl fun i hi => ?_
  rw [show h.isHermitian.eigenvalues i = 0 from not_not.mp (mem_filter.mp hi).2, zero_add]

/-- The rank gain gives the exact logarithmic slope. At equal ranks this is a finite limit. -/
theorem logDet_asymptotic {W T : Mat D} (hw : W.PosSemidef) (ht : T.PosSemidef) :
    Tendsto (fun ε : ℝ => logDet (W + ε • 1) (T + ε • 1) -
      Real.log ε * ((T.rank - (W.rank : ℝ)) / (2 * D))) (𝓝[>] 0)
      (𝓝 ((regularLog hw 0 - regularLog ht 0) / (2 * D))) := by
  refine ((regularLog_limit hw |>.sub (regularLog_limit ht)).div_const (2 * D : ℝ)).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with ε he
  have hp {A : Mat D} (h : A.PosSemidef) : (A + ε • 1).det ≠ 0 :=
    (PosDef.posSemidef_add h (PosDef.one.smul (show 0 < ε from he))).det_pos.ne'
  rw [logDet, Real.log_div (hp ht) (hp hw), log_shift ht he, log_shift hw he]
  ring

theorem logDet_diverges {W T : Mat D} (hw : W.PosSemidef) (ht : T.PosSemidef)
    (hr : W.rank < T.rank) (hd : 0 < D) :
    Tendsto (fun ε : ℝ => logDet (W + ε • 1) (T + ε • 1)) (𝓝[>] 0) atBot := by
  have hp : 0 < (T.rank - (W.rank : ℝ)) / (2 * D) :=
    div_pos (sub_pos.mpr (by exact_mod_cast hr)) (by positivity)
  simpa only [sub_add_cancel] using
    (logDet_asymptotic hw ht).add_atBot (Real.tendsto_log_nhdsGT_zero.atBot_mul_const hp)

end StableSSL.Covariance
