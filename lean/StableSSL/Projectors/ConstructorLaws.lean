module

public import StableSSL.Shrinkage
public import StableSSL.SIGReg
public import StableSSL.Projectors.Normalization
public import StableSSL.Projectors.Losses
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Closed-loop analytical laws for SSL projector design:
1. Centroid-expansion slope ceiling for MMSE-LW (`mmse_centroid_slope_bound`, `mmse_batch_slope_bound`).
2. Quantitative norm-budget energy bound for semi-orthogonal projections (`norm_budget_average_variance`,
   `norm_budget_deficit`) and constant-slice EP lower bound for arbitrary offset (`sigreg_constant_slice_lower_bound`).
3. Restricted Euclidean similarity symmetry of full shrunk MMSE-LW (`lw_shift_invariant`,
   `lw_orth_scale_invariant`) versus a LayerNorm fixed point that fails BatchNorm standardization
   (`ln_fixed_point_fails_gaussian_targets`). -/
open Matrix Finset Real StableSSL.Covariance StableSSL.VISReg

@[expose] public noncomputable section
namespace StableSSL.Projectors.ConstructorLaws

variable {B V d D : ℕ}

/-! ### 1. Centroid-expansion directional slope ceiling for MMSE-LW -/

/-- Exact AM-GM ceiling on each active mode's MMSE expansion slope. -/
theorem snr_weight_le_half {g : ℝ} (hg : 0 ≤ g) :
    2 * g / (1 + g) ^ 2 ≤ 1 / 2 := by
  have hp : 0 < (1 + g) ^ 2 := by positivity
  rw [div_le_div_iff₀ hp (by norm_num : (0 : ℝ) < 2)]
  nlinarith [sq_nonneg (1 - g)]

/-- SNR-independent ceiling on the centroid-expansion derivative of MMSE.
Unlike a rank floor on the loss value, this directly bounds how much slope
remains along centroid expansion as output width `D` grows past `rank(S)`. -/
theorem mmse_centroid_slope_bound {L S : Mat D} (hl : IsUnit L.det) (hs : S.PosSemidef)
    (hd : 0 < D) :
    let N := L * Lᵀ
    |deriv (fun a : ℝ => mmse N (N + a ^ 2 • S)) 1| ≤ S.rank / (2 * (D : ℝ)) := by
  intro N
  let γ := (whiten_psd L hs).isHermitian.eigenvalues
  have hg (i : Fin D) : 0 ≤ γ i := (whiten_psd L hs).eigenvalues_nonneg i
  have hderiv := (centroid_slopes hl hs hd).1.deriv
  rw [hderiv, abs_div, abs_neg, abs_of_pos (by positivity : (0 : ℝ) < D)]
  have hsum_nonneg : 0 ≤ ∑ i : Fin D, 2 * γ i / (1 + γ i) ^ 2 :=
    sum_nonneg fun i _ => div_nonneg (mul_nonneg (by norm_num) (hg i)) (sq_nonneg _)
  rw [abs_of_nonneg hsum_nonneg]
  have hlinv : IsUnit L⁻¹.det := by
    simp [det_nonsing_inv, isUnit_iff_ne_zero, hl.ne_zero]
  have hrank : (#{i : Fin D | γ i ≠ 0} : ℝ) = S.rank := by
    have hcard := (whiten_psd L hs).isHermitian.rank_eq_card_non_zero_eigs
    have hr : (L⁻¹ * S * L⁻¹ᵀ).rank = S.rank := by
      rw [rank_mul_eq_left_of_isUnit_det _ _ (by rwa [det_transpose]),
        rank_mul_eq_right_of_isUnit_det _ _ hlinv]
    have hfin : #{i : Fin D | γ i ≠ 0} = Fintype.card {i : Fin D // γ i ≠ 0} := by
      rw [Fintype.card_subtype]
    exact_mod_cast (hfin.trans (hcard.symm.trans hr))
  have hsum_le : ∑ i : Fin D, 2 * γ i / (1 + γ i) ^ 2 ≤ (S.rank : ℝ) / 2 := by
    calc
      ∑ i : Fin D, 2 * γ i / (1 + γ i) ^ 2
          ≤ ∑ i : Fin D, if γ i ≠ 0 then (1 / 2 : ℝ) else 0 := by
            refine sum_le_sum fun i _ => ?_
            by_cases h0 : γ i = 0
            · simp [h0]
            · simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
              exact snr_weight_le_half (hg i)
      _ = (#{i : Fin D | γ i ≠ 0} : ℝ) * (1 / 2) := by
            rw [← sum_filter, sum_const, nsmul_eq_mul]
      _ = S.rank / 2 := by rw [hrank]; ring
  calc
    (∑ i : Fin D, 2 * γ i / (1 + γ i) ^ 2) / (D : ℝ)
        ≤ ((S.rank : ℝ) / 2) / (D : ℝ) := div_le_div_of_nonneg_right hsum_le (by positivity)
    _ = (S.rank : ℝ) / (2 * (D : ℝ)) := by ring

/-- Batch-rank specialization: for `B + 1` distinct objects, the centroid-expansion
slope magnitude is at most `min(D, B) / (2D)` regardless of SNR. -/
theorem mmse_batch_slope_bound {L : Mat D} (hl : IsUnit L.det)
    (M : Matrix (Fin (B + 1)) (Fin D) ℝ) (hd : 0 < D) :
    let N := L * Lᵀ
    let S := scatter (center M) (B + 1 : ℝ)
    |deriv (fun a : ℝ => mmse N (N + a ^ 2 • S)) 1| ≤ (min D B : ℕ) / (2 * (D : ℝ)) := by
  intro N S
  have hs : S.PosSemidef := scatter_psd (center M) (by positivity)
  have hr : S.rank ≤ min D B := le_min S.rank_le_height (centroid_rank M)
  refine (mmse_centroid_slope_bound hl hs hd).trans ?_
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  exact_mod_cast hr

/-! ### 2. Norm-budget obstruction & constant-slice lower bound for Gaussianizers -/

/-- A semi-orthogonal column matrix `W` (`Wᵀ W = I_D`) never increases row squared norms. -/
theorem semi_orth_row_norm_le (W : Matrix (Fin d) (Fin D) ℝ) (hw : Wᵀ * W = 1)
    (x : Fin d → ℝ) :
    ∑ j : Fin D, (Wᵀ *ᵥ x) j ^ 2 ≤ ∑ k : Fin d, x k ^ 2 := by
  let P : Matrix (Fin d) (Fin d) ℝ := W * Wᵀ
  have hPsym : Pᵀ = P := by simp [P, transpose_mul]
  have hPidem : P * P = P := by
    simp only [P, Matrix.mul_assoc, ← Matrix.mul_assoc Wᵀ W, hw, Matrix.one_mul]
  let r : Fin d → ℝ := (1 - P) *ᵥ x
  have hnonneg : 0 ≤ r ⬝ᵥ r := sum_nonneg fun k _ => mul_self_nonneg _
  have hQidem : (1 - P)ᵀ * (1 - P) = 1 - P := by
    rw [transpose_sub, transpose_one, hPsym, Matrix.sub_mul, Matrix.one_mul,
      Matrix.mul_sub, Matrix.mul_one, hPidem, sub_self, sub_zero]
  have hrr : r ⬝ᵥ r = x ⬝ᵥ x - (Wᵀ *ᵥ x) ⬝ᵥ (Wᵀ *ᵥ x) := by
    have h1 : r ⬝ᵥ r = x ⬝ᵥ ((1 - P) *ᵥ x) := by
      rw [show r = (1 - P) *ᵥ x from rfl, dotProduct_mulVec, ← transpose_transpose (1 - P),
        mulVec_transpose, vecMul_vecMul, transpose_transpose, hQidem, ← dotProduct_mulVec]
      rw [dotProduct_comm, ← mulVec_transpose, transpose_sub, transpose_one, hPsym,
        dotProduct_comm, transpose_sub, transpose_one, hPsym]
    have h2 : (Wᵀ *ᵥ x) ⬝ᵥ (Wᵀ *ᵥ x) = x ⬝ᵥ (P *ᵥ x) := by
      rw [dotProduct_mulVec, vecMul_transpose, ← mulVec_mulVec, dotProduct_comm]
    rw [h1, h2, sub_mulVec, one_mulVec, dotProduct_sub]
  have hle : (Wᵀ *ᵥ x) ⬝ᵥ (Wᵀ *ᵥ x) ≤ x ⬝ᵥ x := by linarith
  simpa only [dotProduct, sq] using hle

/-- Quantitative energy/norm-budget law: if encoder rows have average squared norm at most `Rsq`
and `W` is semi-orthogonal (`Wᵀ W = I_D`), then the average per-coordinate variance plus squared
mean of `Z = H W` is at most `Rsq / D`. -/
theorem norm_budget_average_variance (H : Matrix (Fin B) (Fin d) ℝ)
    (W : Matrix (Fin d) (Fin D) ℝ) (hw : Wᵀ * W = 1) (hb : 0 < B) (hd : 0 < D)
    {Rsq : ℝ} (hR : (∑ i : Fin B, ∑ k : Fin d, H i k ^ 2) / B ≤ Rsq) :
    let Z := H * W
    ((∑ j : Fin D, variance Z j) + ∑ j : Fin D, meanRow Z j ^ 2) / D ≤ Rsq / D := by
  intro Z
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  rw [← sum_add_distrib]
  simp_rw [← energy Z _ hb]
  rw [← Finset.sum_div, sum_comm]
  refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (by positivity)).trans hR
  have hrow (j : Fin D) : Z i j = (Wᵀ *ᵥ H i) j := by
    simp [Z, Matrix.mul_apply, mulVec, dotProduct, mul_comm]
  simp_rw [hrow]
  exact semi_orth_row_norm_le W hw (H i)

/-- Whenever `Rsq < D`, average per-coordinate variance falls strictly below `1` by at least
`1 - Rsq / D`, and at least one coordinate has strictly sub-unit variance. -/
theorem norm_budget_deficit (H : Matrix (Fin B) (Fin d) ℝ)
    (W : Matrix (Fin d) (Fin D) ℝ) (hw : Wᵀ * W = 1) (hb : 0 < B) (hd : 0 < D)
    {Rsq : ℝ} (hR : (∑ i : Fin B, ∑ k : Fin d, H i k ^ 2) / B ≤ Rsq) (hstarve : Rsq < D) :
    let Z := H * W
    (∑ j : Fin D, variance Z j) / D ≤ Rsq / D ∧
    1 - Rsq / D ≤ 1 - (∑ j : Fin D, variance Z j) / D ∧
    ∃ j : Fin D, variance Z j < 1 := by
  intro Z
  have hbud := norm_budget_average_variance H W hw hb hd hR
  dsimp only at hbud
  have hmean : 0 ≤ (∑ j : Fin D, meanRow Z j ^ 2) / D :=
    div_nonneg (sum_nonneg fun j _ => sq_nonneg _) (by positivity)
  have hvar : (∑ j : Fin D, variance Z j) / D ≤ Rsq / D := by
    rw [add_div] at hbud
    linarith
  refine ⟨hvar, by linarith, ?_⟩
  by_contra! hall
  have hsum : (D : ℝ) ≤ ∑ j : Fin D, variance Z j := by
    calc
      (D : ℝ) = ∑ _j : Fin D, (1 : ℝ) := by simp
      _ ≤ ∑ j : Fin D, variance Z j := sum_le_sum fun j _ => hall j
  have hge1 : 1 ≤ (∑ j : Fin D, variance Z j) / D := by
    rwa [one_le_div (by positivity : (0 : ℝ) < D)]
  have hlt1 : Rsq / D < 1 := (div_lt_one (by positivity : (0 : ℝ) < D)).mpr hstarve
  linarith

/-- Constant-slice lower bound for the SIGReg plugin integrand at *any* constant offset `c ∈ ℝ`
(covering learned LayerNorm affine parameters `γ, β` where `vᵀ h = c` can be nonzero). -/
theorem sigreg_constant_slice_lower_bound (hb : 0 < B) (c t : ℝ) :
    (B : ℝ) * (1 - SIGReg.phi t) ^ 2 * SIGReg.phi t ≤
      SIGReg.plugin (fun _ : Fin B => c) t := by
  have hB : (B : ℝ) ≠ 0 := by positivity
  have hre : SIGReg.re (fun _ : Fin B => c) t = cos (t * c) := by
    simp [SIGReg.re, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hB]
  have him : SIGReg.im (fun _ : Fin B => c) t = sin (t * c) := by
    simp [SIGReg.im, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hB]
  unfold SIGReg.plugin
  rw [hre, him]
  have hphi : 0 < SIGReg.phi t := exp_pos _
  have hcos : cos (t * c) ≤ 1 := cos_le_one _
  have htrig : (cos (t * c) - SIGReg.phi t) ^ 2 + sin (t * c) ^ 2 =
      1 - 2 * cos (t * c) * SIGReg.phi t + SIGReg.phi t ^ 2 := by
    have hsc := Real.sin_sq_add_cos_sq (t * c)
    nlinarith
  have hineq : (1 - SIGReg.phi t) ^ 2 ≤ (cos (t * c) - SIGReg.phi t) ^ 2 + sin (t * c) ^ 2 := by
    rw [htrig]
    nlinarith
  have hBp : 0 ≤ (B : ℝ) := by positivity
  nlinarith [mul_nonneg hBp hphi.le]

/-- At any nonzero frequency `t ≠ 0`, a constant slice pays a strictly positive SIGReg penalty. -/
theorem sigreg_constant_slice_pos (hb : 0 < B) (c : ℝ) {t : ℝ} (ht : t ≠ 0) :
    0 < SIGReg.plugin (fun _ : Fin B => c) t := by
  have hphi_lt : SIGReg.phi t < 1 := by
    unfold SIGReg.phi
    rw [exp_lt_one_iff]
    have : 0 < t ^ 2 := sq_pos_of_ne_zero ht
    linarith
  have hphi_pos : 0 < SIGReg.phi t := exp_pos _
  have hpos : 0 < (B : ℝ) * (1 - SIGReg.phi t) ^ 2 * SIGReg.phi t := by
    have h1 : 0 < 1 - SIGReg.phi t := sub_pos.mpr hphi_lt
    positivity
  exact hpos.trans_le (sigreg_constant_slice_lower_bound hb c t)

/-- Hyperplane transversality: if every row of `H` lies on `{h | h ⬝ᵥ v = c}` and `v = W *ᵥ u`,
then the slice `u` of `Z = H W` is identically constant `c`. -/
theorem constant_slice_of_range (H : Matrix (Fin B) (Fin d) ℝ) (W : Matrix (Fin d) (Fin D) ℝ)
    (v : Fin d → ℝ) (u : Fin D → ℝ) (c : ℝ)
    (hH : ∀ i, H i ⬝ᵥ v = c) (hv : W *ᵥ u = v) (i : Fin B) :
    (H * W) i ⬝ᵥ u = c := by
  have hrow : (H * W) i ⬝ᵥ u = H i ⬝ᵥ (W *ᵥ u) := by
    simp only [Matrix.mul_apply, dotProduct, mulVec, sum_mul, mul_sum, mul_assoc]
    rw [sum_comm]
  rw [hrow, hv, hH i]

/-! ### 3. Restricted Euclidean similarity symmetry of full shrunk MMSE-LW vs LN/BN separation -/

/-- Exact channel-wise mean shift invariance of the within-object residuals and centered
centroids: adding any bias `b ∈ ℝ^D` to every view of every object leaves both centered arrays
identically unchanged (end-to-end invariance of the Ledoit-Wolf shrinkage weight and both
covariance-SNR losses follows by composing with the covariance formulas). -/
theorem lw_shift_invariant (Z : Fin B → Matrix (Fin V) (Fin D) ℝ) (β : Fin D → ℝ)
    (hb : 0 < B) (hv : 0 < V) :
    let Z' := fun b => Z b + of fun _ j => β j
    let M := of fun b => meanRow (Z b)
    let M' := of fun b => meanRow (Z' b)
    (∀ b, center (Z' b) = center (Z b)) ∧ center M' = center M := by
  intro Z' M M'
  have hB : (B : ℝ) ≠ 0 := by positivity
  have hV : (V : ℝ) ≠ 0 := by positivity
  have hm (b : Fin B) (j : Fin D) : meanRow (Z' b) j = meanRow (Z b) j + β j := by
    simp only [meanRow, Z', Matrix.add_apply, of_apply, sum_add_distrib, sum_const,
      card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  constructor
  · intro b
    ext v j
    simp only [center, Z', Matrix.add_apply, of_apply, hm]
    ring
  · ext b j
    have hgrand : meanRow M' j = meanRow M j + β j := by
      have hsum : ∑ b : Fin B, meanRow (Z' b) j = (∑ b : Fin B, meanRow (Z b) j) + B * β j := by
        simp only [hm, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (∑ b : Fin B, meanRow (Z' b) j) / B = (∑ b : Fin B, meanRow (Z b) j) / B + β j
      rw [hsum]
      field_simp
    simp only [center, M', M, of_apply, hm, hgrand]
    ring

/-- Conjugating a matrix by an orthogonal matrix `Q` (`Qᵀ Q = I`) preserves Frobenius norm squared
and trace. -/
theorem orth_frobSq_trace (A Q : Mat D) (hq : Qᵀ * Q = 1) :
    frobSq (Qᵀ * A * Q) = frobSq A ∧ (Qᵀ * A * Q).trace = A.trace := by
  have hqq : Q * Qᵀ = 1 := mul_eq_one_comm.mp hq
  constructor
  · rw [frobSq_trace, frobSq_trace, transpose_mul, transpose_mul, transpose_transpose]
    calc
      (Qᵀ * A * Q * (Qᵀ * (Aᵀ * Q))).trace
          = (Qᵀ * A * (Q * Qᵀ) * Aᵀ * Q).trace := by simp only [Matrix.mul_assoc]
      _ = (Qᵀ * A * Aᵀ * Q).trace := by rw [hqq, Matrix.mul_one]
      _ = (Q * Qᵀ * (A * Aᵀ)).trace := by
            rw [trace_mul_comm (Qᵀ * A * Aᵀ) Q]
            simp only [Matrix.mul_assoc]
      _ = (A * Aᵀ).trace := by rw [hqq, Matrix.one_mul]
  · rw [trace_mul_comm (Qᵀ * A) Q, ← Matrix.mul_assoc, hqq, Matrix.one_mul]

/-- Exact Euclidean similarity (`z ↦ a Q z`, `a ≠ 0`, `Qᵀ Q = I`) invariance of the recomputed
Ledoit-Wolf shrinkage coefficient `min 1 (max 0 (disp / δsq))` above absolute numerical floors. -/
theorem lw_alpha_orth_scale_invariant (X : Fin B → Mat D) (Q : Mat D) (hq : Qᵀ * Q = 1)
    {a : ℝ} (ha : a ≠ 0) :
    let X' : Fin B → Mat D := fun b => (a ^ 2) • (Qᵀ * X b * Q)
    let W := (B : ℝ)⁻¹ • ∑ b, X b
    let W' := (B : ℝ)⁻¹ • ∑ b, X' b
    let μ := W.trace / D
    let μ' := W'.trace / D
    let disp := max 0 ((∑ b, frobSq (X b)) / B - frobSq W) / (B - 1 : ℝ)
    let disp' := max 0 ((∑ b, frobSq (X' b)) / B - frobSq W') / (B - 1 : ℝ)
    let δsq := max 0 (frobSq W - D * μ ^ 2)
    let δsq' := max 0 (frobSq W' - D * μ' ^ 2)
    disp' = a ^ 4 * disp ∧ δsq' = a ^ 4 * δsq ∧
    (0 < δsq → min 1 (max 0 (disp' / δsq')) = min 1 (max 0 (disp / δsq))) := by
  intro X' W W' μ μ' disp disp' δsq δsq'
  have ha4_pos : 0 < a ^ 4 := by
    have : 0 < a ^ 2 := sq_pos_of_ne_zero ha
    nlinarith [show a ^ 4 = (a ^ 2) ^ 2 by ring]
  have hW' : W' = (a ^ 2) • (Qᵀ * W * Q) := by
    simp only [W', W, X', ← smul_sum, ← Matrix.mul_sum, ← Matrix.sum_mul, Matrix.mul_smul,
      Matrix.smul_mul, smul_comm (a ^ 2) ((B : ℝ)⁻¹)]
  have hfX (b : Fin B) : frobSq (X' b) = a ^ 4 * frobSq (X b) := by
    simp only [X', frobSq_smul, (orth_frobSq_trace (X b) Q hq).1]
    ring
  have hfW : frobSq W' = a ^ 4 * frobSq W := by
    simp only [hW', frobSq_smul, (orth_frobSq_trace W Q hq).1]
    ring
  have hμ' : μ' = a ^ 2 * μ := by
    simp only [μ', μ, hW', trace_smul, smul_eq_mul, (orth_frobSq_trace W Q hq).2, mul_div_assoc]
  have hdisp : disp' = a ^ 4 * disp := by
    have hnum : (∑ b, frobSq (X' b)) / B - frobSq W' =
        a ^ 4 * ((∑ b, frobSq (X b)) / B - frobSq W) := by
      simp only [hfX, hfW, ← mul_sum, mul_div_assoc, mul_sub]
    simp only [disp', disp, hnum]
    rw [← mul_zero (a ^ 4), ← mul_max_of_nonneg _ _ ha4_pos.le, mul_zero, mul_div_assoc]
  have hδ : δsq' = a ^ 4 * δsq := by
    have hnum : frobSq W' - D * μ' ^ 2 = a ^ 4 * (frobSq W - D * μ ^ 2) := by
      rw [hfW, hμ']
      ring
    simp only [δsq', δsq, hnum]
    rw [← mul_zero (a ^ 4), ← mul_max_of_nonneg _ _ ha4_pos.le, mul_zero]
  refine ⟨hdisp, hδ, fun hpos => ?_⟩
  rw [hdisp, hδ, mul_div_mul_left _ _ ha4_pos.ne']

/-- Exact Euclidean similarity (`z ↦ a Q z`, `a ≠ 0`, `Qᵀ Q = I`) invariance of the
Ledoit-Wolf shrunk + relative-jittered noise matrix and both covariance-SNR losses
(combine with `lw_alpha_orth_scale_invariant` for recomputed `α_LW` above absolute floors;
contrast `RatioTrace.refit`, which proves non-orthogonal channel rescaling breaks shrinkage). -/
theorem lw_orth_scale_invariant (W S : Mat D) (Q : Mat D) (hq : Qᵀ * Q = 1)
    {a : ℝ} (ha : a ≠ 0) (α jrel : ℝ) :
    let W' := (a ^ 2) • (Qᵀ * W * Q)
    let S' := (a ^ 2) • (Qᵀ * S * Q)
    let μ := W.trace / D
    let μ' := W'.trace / D
    let N := noise W α (jrel * μ)
    let N' := noise W' α (jrel * μ')
    N' = (a ^ 2) • (Qᵀ * N * Q) ∧
    mmse N' (N' + S') = mmse N (N + S) ∧
    logDet N' (N' + S') = logDet N (N + S) := by
  intro W' S' μ μ' N N'
  have hQunit : IsUnit Q.det := by
    have hdet : Q.det * Q.det = 1 := by
      have := congrArg Matrix.det hq
      rwa [det_mul, det_transpose, det_one] at this
    exact isUnit_iff_exists_inv.mpr ⟨Q.det, hdet⟩
  have hPunit : IsUnit ((a • Qᵀ).det) := by
    rw [det_smul, det_transpose, Fintype.card_fin]
    exact (IsUnit.mk0 a ha).pow D |>.mul hQunit
  have hμ' : μ' = a ^ 2 * μ := by
    simp only [μ', μ, W', trace_smul, smul_eq_mul, (orth_frobSq_trace W Q hq).2, mul_div_assoc]
  have hN' : N' = (a ^ 2) • (Qᵀ * N * Q) := by
    have htr : W'.trace / (D : ℝ) = a ^ 2 * (W.trace / (D : ℝ)) := hμ'
    simp only [N', N, noise, htr, hμ', W', Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul,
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
  refine ⟨hN', ?_, ?_⟩
  · rw [hcongT, hcongN]
    exact (congruence N (N + S) (a • Qᵀ) hPunit).1
  · rw [hcongT, hcongN]
    exact (congruence N (N + S) (a • Qᵀ) hPunit).2

/-- Explicit `B × 2` (`B ≥ 2`) fixed point of row-wise LayerNorm (`mean = 0`, `var = 1` per row)
that nevertheless has nonzero channel means `±1` and zero channel variance, forcing strictly
positive SIGReg penalty at every nonzero frequency `t ≠ 0` — whereas BatchNorm standardizes
every non-constant channel to mean `0` and variance `1`. -/
theorem ln_fixed_point_fails_gaussian_targets (hb : 0 < B) {t : ℝ} (ht : t ≠ 0) :
    let X : Matrix (Fin B) (Fin 2) ℝ := of fun _ j => if j = 0 then -1 else 1
    (∀ i, removeMean (X i) = X i ∧
      scaleBlock (1 / 2) 0 (removeMean (X i)) = X i) ∧
    meanRow X 0 = -1 ∧ meanRow X 1 = 1 ∧
    variance X 0 = 0 ∧ variance X 1 = 0 ∧
    0 < SIGReg.plugin (fun i => X i 0) t ∧ 0 < SIGReg.plugin (fun i => X i 1) t := by
  intro X
  have hB : (B : ℝ) ≠ 0 := by positivity
  have hrow_rm (i : Fin B) : removeMean (X i) = X i := by
    funext j
    fin_cases j <;> norm_num [removeMean, X, Fin.sum_univ_two]
  have hrow_sc (i : Fin B) : scaleBlock (1 / 2) 0 (removeMean (X i)) = X i := by
    funext j
    rw [hrow_rm]
    fin_cases j <;> norm_num [scaleBlock, X, dotProduct, Fin.sum_univ_two]
  have hm0 : meanRow X 0 = -1 := by
    simp [meanRow, X, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hB]
  have hm1 : meanRow X 1 = 1 := by
    simp [meanRow, X, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hB]
  have hv0 : variance X 0 = 0 := by
    simp [variance, center, hm0, X]
  have hv1 : variance X 1 = 0 := by
    simp [variance, center, hm1, X]
  refine ⟨fun i => ⟨hrow_rm i, hrow_sc i⟩, hm0, hm1, hv0, hv1, ?_, ?_⟩
  · simpa [X] using sigreg_constant_slice_pos hb (-1) ht
  · simpa [X] using sigreg_constant_slice_pos hb 1 ht

/-- Non-collapsed `3 × 4` fixed point of row-wise LayerNorm (`LN(X) = X` with `eps = 0`)
where every channel is non-constant (`variance = 8/9 > 0`) so BatchNorm (`VISReg.standardize`
with small floor `δ ≤ √(8/9)`) genuinely restores exact mean `0` and unit variance `1` on
every column, whereas LayerNorm leaves every column with nonzero mean `±1/3` and variance `8/9 ≠ 1`.
Note: this proves insufficiency of row-wise LN on outputs; it does not model hidden-layer dynamics. -/
theorem ln_nonconstant_fixed_point_vs_bn {δ : ℝ} (hδ0 : 0 < δ) (hδ : δ ≤ √(8 / 9 : ℝ)) :
    let X : Matrix (Fin 3) (Fin 4) ℝ :=
      !![-1,  1,  1, -1;
         -1,  1, -1,  1;
          1, -1,  1, -1]
    (∀ i, removeMean (X i) = X i ∧
      scaleBlock (1 / 4) 0 (removeMean (X i)) = X i) ∧
    (∀ j, meanRow X j ≠ 0 ∧ variance X j = 8 / 9) ∧
    (∀ j, meanRow (standardize X δ) j = 0 ∧ variance (standardize X δ) j = 1) := by
  intro X
  have hrow_rm (i : Fin 3) : removeMean (X i) = X i := by
    funext j
    fin_cases i <;> fin_cases j <;> norm_num [removeMean, X, Fin.sum_univ_four]
  have hrow_sc (i : Fin 3) : scaleBlock (1 / 4) 0 (removeMean (X i)) = X i := by
    funext j
    rw [hrow_rm]
    fin_cases i <;> fin_cases j <;> norm_num [scaleBlock, X, dotProduct, Fin.sum_univ_four]
  have hcol (j : Fin 4) : meanRow X j ≠ 0 ∧ variance X j = 8 / 9 := by
    fin_cases j <;> constructor <;>
      norm_num [meanRow, variance, center, X, Fin.sum_univ_three]
  refine ⟨fun i => ⟨hrow_rm i, hrow_sc i⟩, hcol, fun j => ?_⟩
  refine ⟨(standardized X j (by omega)).1, ?_⟩
  rw [unit_variance X j (by omega) hδ0, (hcol j).2]
  exact hδ

end StableSSL.Projectors.ConstructorLaws
