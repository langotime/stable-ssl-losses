module

public import StableSSL.VISReg
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Backward pass of MMSE-LW on the complete projected batch.
Use the forward pass's detached shrinkage and selected Cholesky retry.
The isotropic target and the scale of the jitter remain differentiable. -/

open Matrix Finset StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.Projectors.MMSE

variable {B V D n : ℕ} {t : ℝ}

abbrev Rows (n D : ℕ) := Matrix (Fin n) (Fin D) ℝ
abbrev Batch (B V D : ℕ) := Fin B → Rows V D

/-- Fixed for a single backward pass. The fallback also adds a constant. -/
structure Branch where
  α : ℝ
  rel : ℝ
  floor : ℝ
  offset : ℝ

def Branch.jitter (p : Branch) (μ : ℝ) := p.rel * max μ p.floor + p.offset

def Branch.rate (p : Branch) (μ : ℝ) := if p.floor < μ then p.rel else 0

def centroids (Z : Batch B V D) : Rows B D := of fun b => meanRow (Z b)

def dof (B V : ℕ) : ℝ := B * ((V : ℝ) - 1)

def withinCov (Z : Batch B V D) : Mat D :=
  ∑ b, scatter (center (Z b)) (dof B V)

def signal (Z : Batch B V D) := scatter (center (centroids Z)) B

def regularized (p : Branch) (W : Mat D) := noise W p.α (p.jitter (W.trace / D))

def loss (p : Branch) (Z : Batch B V D) : ℝ :=
  let N := regularized p (withinCov Z)
  mmse N (N + signal Z)

private theorem jitter_slope (p : Branch) {μ : ℝ → ℝ} {u : ℝ}
    (h : HasDerivAt μ u t) (hne : μ t ≠ p.floor) :
    HasDerivAt (fun s => p.jitter (μ s)) (p.rate (μ t) * u) t := by
  rcases lt_or_gt_of_ne hne with hl | hg
  · rw [Branch.rate, ite_eq_right hl.not_gt, zero_mul]
    refine (hasDerivAt_const t (p.rel * p.floor + p.offset)).congr_of_eventuallyEq ?_
    filter_upwards [h.continuousAt.eventually (gt_mem_nhds hl)] with s hs
    rw [Branch.jitter, max_eq_right hs.le]
  · rw [Branch.rate, ite_eq_left hg]
    refine ((h.const_mul p.rel).add_const p.offset).congr_of_eventuallyEq ?_
    filter_upwards [h.continuousAt.eventually (lt_mem_nhds hg)] with s hs
    rw [Branch.jitter, max_eq_left hs.le]

/-- The shift of the mean makes no contribution against already centered rows. -/
private theorem center_cross (X U : Rows n D) (hn : 0 < n) :
    (center X)ᵀ * center U = (center X)ᵀ * U := by
  ext i j
  rw [Matrix.mul_apply, Matrix.mul_apply]
  simp only [transpose_apply, show ∀ k, center U k j = U k j - meanRow U j from fun _ => rfl,
    mul_sub, sum_sub_distrib, ← sum_mul, VISReg.centered X i hn, zero_mul, sub_zero]

def scatterChange (X U : Rows n D) (d : ℝ) : Mat D :=
  d⁻¹ • ((center X)ᵀ * U + Uᵀ * center X)

private theorem scatter_slope {X : ℝ → Rows n D} {U : Rows n D}
    (h : ∀ i j, HasDerivAt (fun s => X s i j) (U i j) t) (hn : 0 < n) (d : ℝ)
    (i j : Fin D) : HasDerivAt (fun s => scatter (center (X s)) d i j)
      (scatterChange (X t) U d i j) t := by
  have hc (k l) : HasDerivAt (fun s => center (X s) k l) (center U k l) t :=
    (h k l).sub ((HasDerivAt.fun_sum fun r _ => h r l).div_const _)
  have e := congrArg transpose (center_cross (X t) U hn)
  rw [transpose_mul, transpose_mul, transpose_transpose] at e
  rw [scatterChange, ← center_cross (X t) U hn, ← e, add_comm]
  simp only [scatter, Matrix.smul_apply, smul_eq_mul, Matrix.add_apply, Matrix.mul_apply,
    transpose_apply, ← sum_add_distrib]
  exact (HasDerivAt.fun_sum fun k _ => (hc k i).fun_mul (hc k j)).const_mul _

/-- Adjoint of the noise change. The trace term includes both live isotropic paths. -/
def pullNoise (α r : ℝ) (A : Mat D) : Mat D :=
  (1 - α) • A + ((α + r) * (A.trace / D)) • 1

private theorem pullNoise_trace (α r : ℝ) (A U : Mat D) :
    trace (A * noise U α (r * (U.trace / D))) = trace (pullNoise α r A * U) := by
  simp only [pullNoise, noise, Matrix.mul_add, Matrix.add_mul, Matrix.smul_mul, Matrix.mul_smul,
    one_mul, mul_one, trace_add, trace_smul, smul_eq_mul]
  ring

/-- Split the inverse-trace differential into two symmetric weights before
moving shrinkage to the within-scatter side. -/
private theorem split_trace (N S P Q : Mat D) (ht : IsUnit (N + S).det) :
    let R := (N + S)⁻¹
    trace (R * (P - (P + Q) * (R * N))) / D =
      trace (((D : ℝ)⁻¹ • (R * S * R)) * P) +
      trace ((-(D : ℝ)⁻¹ • (R * N * R)) * Q) := by
  intro R
  have e : R * S * R = R - R * N * R := by
    apply eq_sub_of_add_eq
    rw [← Matrix.add_mul, ← Matrix.mul_add, add_comm S N, nonsing_inv_mul _ ht, one_mul]
  rw [e, Matrix.mul_sub, trace_sub, ← Matrix.mul_assoc, trace_mul_cycle R (P + Q) (R * N)]
  simp only [Matrix.smul_mul, Matrix.sub_mul, Matrix.mul_add, trace_smul, trace_sub, trace_add,
    smul_eq_mul, div_eq_mul_inv]
  ring

def withinWeight (p : Branch) (W S : Mat D) : Mat D :=
  let R := (regularized p W + S)⁻¹
  pullNoise p.α (p.rate (W.trace / D)) ((D : ℝ)⁻¹ • (R * S * R))

def signalWeight (N S : Mat D) : Mat D :=
  let R := (N + S)⁻¹
  (-(D : ℝ)⁻¹) • (R * N * R)

/-- First treat W and S as separate paths. Invertibility suffices here. -/
theorem covariance_slope (p : Branch) {W S : ℝ → Mat D} {U Y : Mat D}
    (hw : ∀ i j, HasDerivAt (fun s => W s i j) (U i j) t)
    (hs : ∀ i j, HasDerivAt (fun s => S s i j) (Y i j) t)
    (hf : (W t).trace / D ≠ p.floor) (ht : IsUnit (regularized p (W t) + S t).det) :
    HasDerivAt (fun s => mmse (regularized p (W s)) (regularized p (W s) + S s))
      (trace (withinWeight p (W t) (S t) * U) +
       trace (signalWeight (regularized p (W t)) (S t) * Y)) t := by
  have hμ : HasDerivAt (fun s => (W s).trace / D) (U.trace / D) t :=
    (HasDerivAt.fun_sum fun i _ => hw i i).div_const _
  have hn := noise_slope hw p.α (jitter_slope p hμ hf)
  have e := mmse_slope (N := fun s => regularized p (W s))
    (T := fun s => regularized p (W s) + S s) (Q := noise U p.α
      (p.rate ((W t).trace / D) * (U.trace / D)) + Y) hn
    (fun i j => (hn i j).add (hs i j)) ht.ne_zero
  rw [split_trace _ _ _ _ ht, pullNoise_trace] at e
  exact e

private theorem scatter_pull (X U : Rows n D) (d : ℝ) {G : Mat D} (hg : Gᵀ = G) :
    trace (G * scatterChange X U d) =
      trace (Uᵀ * ((2 / d) • (center X * G))) := by
  have e : trace (G * ((center X)ᵀ * U)) = trace (Uᵀ * (center X * G)) := by
    rw [← trace_transpose, transpose_mul, transpose_mul, transpose_transpose, hg,
      Matrix.mul_assoc]
  rw [scatterChange, Matrix.mul_smul, trace_smul, Matrix.mul_add, trace_add, e,
    Matrix.mul_smul, trace_smul, trace_mul_comm G, Matrix.mul_assoc]
  simp only [smul_eq_mul, div_eq_mul_inv]
  ring

def broadcast (V : ℕ) (X : Rows B D) : Batch B V D :=
  fun b => of fun _ j => X b j / V

private theorem centroid_pull (U : Batch B V D) (X : Rows B D) :
    trace ((centroids U)ᵀ * X) = ∑ b, trace ((U b)ᵀ * broadcast V X b) := by
  simp only [trace, diag_apply, Matrix.mul_apply, transpose_apply, centroids,
    meanRow, of_apply, broadcast]
  rw [sum_comm]
  refine sum_congr rfl fun b _ => sum_congr rfl fun i _ => ?_
  rw [Finset.sum_div, sum_mul]
  exact sum_congr rfl fun v _ => by ring

/-- Every row receives a shared transform of the within-object residual
plus a shared transform of the centered centroid. -/
def combine (Z : Batch B V D) (G H : Mat D) : Batch B V D :=
  fun b => (2 / dof B V) • (center (Z b) * G) +
    broadcast V ((2 / (B : ℝ)) • (center (centroids Z) * H)) b

def gradient (p : Branch) (Z : Batch B V D) : Batch B V D :=
  let W := withinCov Z
  let S := signal Z
  combine Z (withinWeight p W S) (signalWeight (regularized p W) S)

private theorem weights_symmetric (p : Branch) (Z : Batch B V D) :
    let W := withinCov Z
    let S := signal Z
    let N := regularized p W
    (withinWeight p W S)ᵀ = withinWeight p W S ∧
      (signalWeight N S)ᵀ = signalWeight N S := by
  intro W S N
  have hw : Wᵀ = W := by
    simp only [W, withinCov, scatter, transpose_sum, transpose_smul, transpose_mul,
      transpose_transpose]
  have hs : Sᵀ = S := by simp [S, signal, scatter]
  have hn : Nᵀ = N := by simp [N, regularized, noise, hw]
  have hr : (N + S)⁻¹ᵀ = (N + S)⁻¹ := by rw [transpose_nonsing_inv, transpose_add, hn, hs]
  unfold N at hr hn ⊢
  simp only [withinWeight, signalWeight, pullNoise, transpose_add, transpose_smul,
    transpose_one, transpose_mul, hr, hs, hn, Matrix.mul_assoc, and_self]

/-- Full directional derivative on any smooth path through the projected batch.
The matrix pairing is the sum of all entrywise products. In particular the path
can include a nonlinear, batch-dependent head. Hold p fixed at this snapshot. -/
theorem batch_slope (p : Branch) {Z : ℝ → Batch B V D} {U : Batch B V D}
    (h : ∀ b v j, HasDerivAt (fun s => Z s b v j) (U b v j) t)
    (hb : 0 < B) (hv : 0 < V)
    (hf : (withinCov (Z t)).trace / D ≠ p.floor)
    (ht : IsUnit (regularized p (withinCov (Z t)) + signal (Z t)).det) :
    HasDerivAt (fun s => loss p (Z s))
      (∑ b, trace ((U b)ᵀ * gradient p (Z t) b)) t := by
  have hm (b j) : HasDerivAt (fun s => centroids (Z s) b j) (centroids U b j) t :=
    (HasDerivAt.fun_sum fun v _ => h b v j).div_const _
  have hw (i j) : HasDerivAt (fun s => withinCov (Z s) i j)
      ((∑ b, scatterChange (Z t b) (U b) (dof B V)) i j) t := by
    simp only [withinCov, Matrix.sum_apply]
    exact HasDerivAt.fun_sum fun b _ => scatter_slope
      (X := fun s => Z s b) (U := U b) (h b) hv _ i j
  have e := covariance_slope (W := fun s => withinCov (Z s)) (S := fun s => signal (Z s))
    p hw (scatter_slope (X := fun s => centroids (Z s)) (U := centroids U) hm hb B) hf ht
  obtain ⟨hg, hh⟩ := weights_symmetric p (Z t)
  rw [Finset.mul_sum, trace_sum, scatter_pull _ _ _ hh, centroid_pull] at e
  simp_rw [scatter_pull _ _ _ hg] at e
  simp only [gradient, combine, Matrix.mul_add, trace_add, sum_add_distrib]
  exact e

private theorem centered_product (X : Rows n D) (G : Mat D) (hn : 0 < n) (j : Fin D) :
    ∑ i, (center X * G) i j = 0 := by
  simp only [Matrix.mul_apply]
  rw [sum_comm]
  simp only [← sum_mul, VISReg.centered X _ hn, zero_mul, sum_const_zero]

/-- A nonzero batch-wide translation cannot be requested as an MMSE output gradient. -/
theorem gradient_sum (p : Branch) (Z : Batch B V D) (hb : 0 < B) (hv : 0 < V)
    (j : Fin D) : ∑ b, ∑ v, gradient p Z b v j = 0 := by
  simp only [gradient, combine, Matrix.add_apply, broadcast, of_apply, Matrix.smul_apply,
    smul_eq_mul, sum_add_distrib, ← mul_sum, centered_product _ _ hv, mul_zero, zero_add, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.sum_div, centered_product _ _ hb, zero_div]

/-- Real-arithmetic version of the object-cluster Gram estimate with shrinkage
enabled. The fallback to full shrinkage and the clipping are detached too. -/
def clusterLW (Z : Batch B V D) (f : ℝ) : ℝ :=
  let W := withinCov Z
  let μ := W.trace / D
  let δ := max 0 (frobSq W - D * μ ^ 2)
  let grams := ∑ b, frobSq (center (Z b) * (center (Z b))ᵀ)
  let dispersion := max 0 (grams / B / ((V : ℝ) - 1) ^ 2 - frobSq W) / ((B : ℝ) - 1)
  if δ ≤ max (10 ^ (-24 : ℤ) * D * μ ^ 2) (10 ^ (-60 : ℤ)) ∨ μ ≤ f then 1
  else min 1 (max 0 (dispersion / max δ (10 ^ (-60 : ℤ))))

theorem clusterLW_bounds (Z : Batch B V D) (f : ℝ) : clusterLW Z f ∈ Set.Icc (0 : ℝ) 1 := by
  unfold clusterLW
  dsimp only
  split
  · exact ⟨zero_le_one, le_rfl⟩
  · exact ⟨le_min zero_le_one (le_max_left _ _), min_le_left _ _⟩

private theorem cov_psd (Z : Batch B V D) (hb : 0 < B) (hv : 1 < V) :
    (withinCov Z).PosSemidef ∧ (signal Z).PosSemidef := by
  have h : (1 : ℝ) < V := by exact_mod_cast hv
  exact ⟨posSemidef_sum _ fun b _ => scatter_psd _ (by unfold dof; positivity),
    scatter_psd _ (by positivity)⟩

/-- The forward batch at t sets α for the entire derivative. No assumption about
differentiability of the clipped estimator is required. -/
theorem stopped_lw_slope {Z : ℝ → Batch B V D} {U : Batch B V D}
    (h : ∀ b v j, HasDerivAt (fun s => Z s b v j) (U b v j) t)
    (hb : 1 < B) (hv : 1 < V) {f rel offset : ℝ}
    (hf : (withinCov (Z t)).trace / D ≠ f)
    (hfloor : 0 < f) (hr : 0 < rel) (ha : 0 ≤ offset) :
    let p : Branch := ⟨clusterLW (Z t) f, rel, f, offset⟩
    HasDerivAt (fun s => loss p (Z s))
      (∑ b, trace ((U b)ᵀ * gradient p (Z t) b)) t := by
  intro p
  have hb' := Nat.zero_lt_of_lt hb
  obtain ⟨hw, hs⟩ := cov_psd (Z t) hb' hv
  have he : 0 < p.jitter ((withinCov (Z t)).trace / D) :=
    add_pos_of_pos_of_nonneg (mul_pos hr (lt_of_lt_of_le hfloor (le_max_right _ _))) ha
  exact batch_slope p h hb' (Nat.zero_lt_of_lt hv) hf (isUnit_iff_ne_zero.mpr
    (regularized_posDef hw hs (clusterLW_bounds _ f) he).2.det_pos.ne')


/-- The two shared weights have opposite signs even if the signal is singular.
This constrains the family of loss gradients beyond the zero sum. -/
theorem weight_signs (p : Branch) (Z : Batch B V D) (hb : 0 < B) (hv : 1 < V)
    (ha : p.α ∈ Set.Icc (0 : ℝ) 1) (hr : 0 ≤ p.rel)
    (he : 0 < p.jitter ((withinCov Z).trace / D)) :
    let W := withinCov Z
    let S := signal Z
    let N := regularized p W
    (withinWeight p W S).PosSemidef ∧ (-signalWeight N S).PosSemidef := by
  intro W S N
  obtain ⟨hw, hs⟩ := cov_psd Z hb hv
  obtain ⟨hn, ht⟩ := regularized_posDef hw hs ha he
  let R := (N + S)⁻¹
  have hR : Rᵀ = R := by
    rw [← conjTranspose_eq_transpose_of_trivial]
    exact ht.inv.isHermitian
  have psd (X : Mat D) (h : X.PosSemidef) :
      ((D : ℝ)⁻¹ • (R * X * R)).PosSemidef := by
    apply PosSemidef.smul _ (by positivity : (0 : ℝ) ≤ (D : ℝ)⁻¹)
    simpa only [conjTranspose_eq_transpose_of_trivial, hR] using h.mul_mul_conjTranspose_same R
  constructor
  · have h := psd S hs
    have hrate : 0 ≤ p.rate (W.trace / D) := by
      unfold Branch.rate
      split <;> first | exact hr | exact le_rfl
    exact (h.smul (sub_nonneg.mpr ha.2)).add (PosSemidef.one.smul
      (mul_nonneg (add_nonneg ha.1 hrate) (div_nonneg h.trace_nonneg (by positivity))))
  · simp only [signalWeight, neg_smul, neg_neg]
    exact psd N hn.posSemidef


section Affine

variable {d : ℕ}

def affineRows (X : Rows n d) (P : Rows d D) (c : Fin D → ℝ) : Rows n D :=
  of fun i j => (X * P) i j + c j

private theorem mean_affine (X : Rows n d) (P : Rows d D) (c : Fin D → ℝ) (hn : 0 < n)
    (j : Fin D) :
    meanRow (affineRows X P c) j = (∑ i, meanRow X i * P i j) + c j := by
  simp only [meanRow, affineRows, of_apply, Matrix.mul_apply, sum_add_distrib, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul, add_div, mul_div_cancel_left₀ _ (by positivity :
      (n : ℝ) ≠ 0)]
  rw [sum_comm, Finset.sum_div]
  congr 1
  exact sum_congr rfl fun i _ => by rw [← sum_mul]; ring

private theorem center_affine (X : Rows n d) (P : Rows d D) (c : Fin D → ℝ) (hn : 0 < n) :
    center (affineRows X P c) = center X * P := by
  ext i j
  simp only [center, of_apply, mean_affine _ _ _ hn]
  simp only [affineRows, of_apply, Matrix.mul_apply,
    sub_mul, sum_sub_distrib]
  ring

def project (X : Batch B V d) (P : Rows d D) (c : Fin D → ℝ) : Batch B V D :=
  fun b => affineRows (X b) P c

private theorem project_centroids (X : Batch B V d) (P : Rows d D) (c : Fin D → ℝ)
    (hv : 0 < V) : centroids (project X P c) = affineRows (centroids X) P c := by
  ext b j
  exact mean_affine (X b) P c hv j

private theorem broadcast_mul (V : ℕ) (X : Rows B D) (P : Rows D d) (b : Fin B) :
    broadcast V X b * P = broadcast V (X * P) b := by
  ext v j
  simp only [broadcast, of_apply, Matrix.mul_apply, Finset.sum_div]
  exact sum_congr rfl fun i _ => by ring

/-- With row convention Z = X P + c, the gradient on X has the same two-term
form. Both weights use P on the left and Pᵀ on the right. -/
theorem project_pull (X : Batch B V d) (P : Rows d D) (c : Fin D → ℝ)
    (G H : Mat D) (hb : 0 < B) (hv : 0 < V) :
    (fun b => combine (project X P c) G H b * Pᵀ) =
      combine X (P * G * Pᵀ) (P * H * Pᵀ) := by
  funext b
  simp only [combine, project_centroids _ _ _ hv, center_affine _ _ _ hb, project,
    center_affine _ _ _ hv, Matrix.add_mul, Matrix.smul_mul, broadcast_mul, Matrix.mul_assoc]

def inputGradient (p : Branch) (X : Batch B V d) (P : Rows d D) (c : Fin D → ℝ) :
    Batch B V d :=
  fun b => gradient p (project X P c) b * Pᵀ

/-- Differentiate through the shared affine head at fixed head parameters. -/
theorem affine_slope (p : Branch) (P : Rows d D) (c : Fin D → ℝ)
    {X : ℝ → Batch B V d} {U : Batch B V d}
    (h : ∀ b v j, HasDerivAt (fun s => X s b v j) (U b v j) t)
    (hb : 0 < B) (hv : 0 < V)
    (hf : (withinCov (project (X t) P c)).trace / D ≠ p.floor)
    (ht : IsUnit (regularized p (withinCov (project (X t) P c)) +
      signal (project (X t) P c)).det) :
    HasDerivAt (fun s => loss p (project (X s) P c))
      (∑ b, trace ((U b)ᵀ * inputGradient p (X t) P c b)) t := by
  have hz (b v j) : HasDerivAt (fun s => project (X s) P c b v j) ((U b * P) v j) t :=
    (HasDerivAt.fun_sum (u := univ) fun i _ => (h b v i).mul_const (P i j)).add_const (c j)
  have e := batch_slope p (Z := fun s => project (X s) P c)
    (U := fun b => U b * P) hz hb hv hf ht
  simp only [transpose_mul, Matrix.mul_assoc, trace_mul_comm Pᵀ] at e
  simpa only [inputGradient, Matrix.mul_assoc] using e

/-- Necessary family for any shared affine head of any width. The weights are
coupled by the forward pass, so arbitrary choices of G and H may be infeasible. -/
theorem affine_family (p : Branch) (X : Batch B V d) (P : Rows d D) (c : Fin D → ℝ)
    (hb : 0 < B) (hv : 1 < V)
    (ha : p.α ∈ Set.Icc (0 : ℝ) 1) (hr : 0 ≤ p.rel)
    (he : 0 < p.jitter ((withinCov (project X P c)).trace / D)) :
    ∃ G H : Mat d, G.PosSemidef ∧ (-H).PosSemidef ∧ inputGradient p X P c = combine X G H := by
  let Z := project X P c
  let W := withinCov Z
  let S := signal Z
  let G := withinWeight p W S
  let H := signalWeight (regularized p W) S
  obtain ⟨hg, hh⟩ := weight_signs p Z hb hv ha hr he
  refine ⟨P * G * Pᵀ, P * H * Pᵀ, ?_, ?_, project_pull X P c G H hb (Nat.zero_lt_of_lt hv)⟩
  · simpa only [conjTranspose_eq_transpose_of_trivial] using hg.mul_mul_conjTranspose_same P
  · simpa only [conjTranspose_eq_transpose_of_trivial, Matrix.mul_neg, Matrix.neg_mul] using
      hh.mul_mul_conjTranspose_same P

end Affine

/-- A shared positive semidefinite row transform pairs nonnegatively with
every difference, since centering cancels between the two rows. -/
private theorem difference_sign (X : Rows n D) {G : Mat D} (hg : G.PosSemidef)
    (i j : Fin n) :
    0 ≤ ((center X * G) i - (center X * G) j) ⬝ᵥ (X i - X j) := by
  have e : (center X * G) i - (center X * G) j = (X i - X j) ᵥ* G := by
    funext k
    simp only [Pi.sub_apply, Matrix.mul_apply, center, of_apply, vecMul, dotProduct,
      ← sum_sub_distrib]
    exact sum_congr rfl fun a _ => by ring
  rw [e, ← dotProduct_mulVec]
  simpa using hg.dotProduct_mulVec_nonneg (X i - X j)

/-- For the output gradient or a shared affine pullback, feature-space
descent cannot increase a within-object squared distance to first order. -/
theorem view_sign (X : Batch B V D) {G H : Mat D}
    (hg : G.PosSemidef) (hb : 0 < B) (hv : 1 < V) (b : Fin B) (v u : Fin V) :
    0 ≤ (combine X G H b v - combine X G H b u) ⬝ᵥ (X b v - X b u) := by
  have h : (1 : ℝ) < V := by exact_mod_cast hv
  have e : combine X G H b v - combine X G H b u =
      (2 / dof B V) • ((center (X b) * G) v - (center (X b) * G) u) := by
    funext j
    simp only [combine, Pi.sub_apply, Pi.smul_apply, Matrix.add_apply, Matrix.smul_apply,
      broadcast, of_apply, smul_eq_mul]
    ring
  rw [e, smul_dotProduct, smul_eq_mul]
  exact mul_nonneg (by unfold dof; positivity) (difference_sign (X b) hg v u)

private theorem centroid_combine (X : Batch B V D) (G H : Mat D) (hv : 0 < V)
    (b : Fin B) : centroids (combine X G H) b =
      (2 / B / (V : ℝ)) • (center (centroids X) * H) b := by
  funext j
  simp only [centroids, of_apply, meanRow, combine, Matrix.add_apply, Matrix.smul_apply,
    broadcast, smul_eq_mul, sum_add_distrib, ← mul_sum, centered_product _ _ hv, mul_zero,
    zero_add, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Pi.smul_apply]
  field_simp

/-- The corresponding descent direction cannot decrease squared distances between
object centroids to first order, including those of distinct paraphrases. -/
theorem centroid_sign (X : Batch B V D) {G H : Mat D} (hh : (-H).PosSemidef)
    (hv : 0 < V) (b a : Fin B) :
    (centroids (combine X G H) b - centroids (combine X G H) a) ⬝ᵥ
      (centroids X b - centroids X a) ≤ 0 := by
  rw [centroid_combine X G H hv b, centroid_combine X G H hv a, ← smul_sub,
    smul_dotProduct, smul_eq_mul]
  apply mul_nonpos_of_nonneg_of_nonpos (by positivity)
  have h := difference_sign (centroids X) hh b a
  rw [Matrix.mul_neg] at h
  let Y := center (centroids X) * H
  change 0 ≤ (-Y b - -Y a) ⬝ᵥ (centroids X b - centroids X a) at h
  rwa [neg_sub_neg, ← neg_sub (Y b), neg_dotProduct, neg_nonneg] at h

/-- Apply to either pairwise sign with x the feature difference and g the
corresponding gradient difference. This is a direct step on free features. -/
theorem gap_slope (x g : Fin D → ℝ) :
    HasDerivAt (fun s : ℝ => (x - s • g) ⬝ᵥ (x - s • g) / 2) (-(g ⬝ᵥ x)) 0 := by
  have h (i : Fin D) : HasDerivAt (fun s : ℝ => (x - s • g) i) ((-g) i) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (g i)).const_sub (x i)
  convert (dot_slope (x := fun s => x - s • g) (y := fun s => x - s • g)
    (u := -g) (v := -g) h h).div_const 2 using 1
  rw [zero_smul, sub_zero, dotProduct_comm x, neg_dotProduct]
  ring

/-- A direct finite step with the sign in centroid_sign also cannot shrink a gap. -/
theorem finite_gap (x g : Fin D → ℝ) (h : g ⬝ᵥ x ≤ 0) (ht : 0 ≤ t) :
    x ⬝ᵥ x ≤ (x - t • g) ⬝ᵥ (x - t • g) := by
  have hn : 0 ≤ g ⬝ᵥ g := Finset.sum_nonneg fun i _ => mul_self_nonneg (g i)
  have hp := mul_nonpos_of_nonneg_of_nonpos ht h
  have hq := mul_nonneg ht (mul_nonneg ht hn)
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_smul,
    smul_dotProduct, smul_dotProduct, dotProduct_smul, dotProduct_comm x g]
  simp only [smul_eq_mul]
  linarith only [hp, hq]

/-- Centroids after one direct step on features, without replaying the encoder. -/
theorem centroid_step (X : Batch B V D) {G H : Mat D} (hh : (-H).PosSemidef)
    (hv : 0 < V) (b a : Fin B) (ht : 0 ≤ t) :
    let Y := X - t • combine X G H
    let gap (Z : Batch B V D) := centroids Z b - centroids Z a
    gap X ⬝ᵥ gap X ≤ gap Y ⬝ᵥ gap Y := by
  intro Y gap
  have e (i : Fin B) : centroids Y i =
      centroids X i - t • centroids (combine X G H) i := by
    funext k
    simp only [Y, centroids, meanRow, of_apply, Pi.sub_apply, Pi.smul_apply,
      Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, sum_sub_distrib, ← mul_sum]
    ring
  have eq : gap Y = gap X - t • gap (combine X G H) := by
    unfold gap
    rw [e, e, smul_sub, sub_sub_sub_comm]
  rw [eq]
  exact finite_gap _ _ (centroid_sign X hh hv b a) ht

end StableSSL.Projectors.MMSE
