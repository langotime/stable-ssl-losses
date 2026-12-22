module

public import StableSSL.InfoNCE
public import StableSSL.LogCoupling
public import StableSSL.Covariance
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Finset Real Matrix

@[expose] public noncomputable section

namespace StableSSL

variable {D B V : ℕ} {t : ℝ}

/-- Product rule for a pair of rows along a scalar path. -/
theorem dot_slope {x y : ℝ → Fin D → ℝ} {u v : Fin D → ℝ}
    (hx : ∀ i, HasDerivAt (fun a => x a i) (u i) t)
    (hy : ∀ i, HasDerivAt (fun a => y a i) (v i) t) :
    HasDerivAt (fun a => x a ⬝ᵥ y a) (u ⬝ᵥ y t + x t ⬝ᵥ v) t := by
  unfold dotProduct
  rw [← sum_add_distrib]
  exact HasDerivAt.fun_sum fun i _ => (hx i).fun_mul (hy i)

namespace LogCoupling

theorem clamp_kink (δ : ℝ) : ¬DifferentiableAt ℝ (fun a => max a δ) δ := by
  intro h
  have l : HasDerivWithinAt (fun a => max a δ) 0 (Set.Iic δ) δ :=
    (hasDerivWithinAt_const δ _ δ).congr (fun _ ha => max_eq_right ha) (max_self _)
  have r : HasDerivWithinAt (fun a => max a δ) 1 (Set.Ici δ) δ :=
    (hasDerivWithinAt_id δ _).congr (fun _ ha => max_eq_left ha) (max_self _)
  have hl := l.derivWithin (uniqueDiffWithinAt_Iic δ)
  have hr := r.derivWithin (uniqueDiffWithinAt_Ici δ)
  rw [h.derivWithin (uniqueDiffWithinAt_Iic δ)] at hl
  rw [h.derivWithin (uniqueDiffWithinAt_Ici δ)] at hr
  exact zero_ne_one (hl.symm.trans hr)

/-- The smooth normalization Jacobian, applied to a perturbation u. -/
theorem normalize_slope {δ : ℝ} {x : ℝ → Fin D → ℝ} {u : Fin D → ℝ}
    (hx : ∀ i, HasDerivAt (fun a => x a i) (u i) t)
    (hd : 0 < δ) (h : δ < √(x t ⬝ᵥ x t)) (i : Fin D) :
    let r := √(x t ⬝ᵥ x t)
    HasDerivAt (fun a => normalize δ (x a) i)
      (u i / r - x t i * (x t ⬝ᵥ u) / r ^ 3) t := by
  intro r
  have hr : 0 < r := hd.trans h
  have hs := (dot_slope hx hx).sqrt (sqrt_pos.mp hr).ne'
  have e := (hx i).fun_div hs hr.ne'
  rw [dotProduct_comm u (x t)] at e
  have eq : (u i * r - x t i * ((x t ⬝ᵥ u + x t ⬝ᵥ u) / (2 * r))) / r ^ 2 =
      u i / r - x t i * (x t ⬝ᵥ u) / r ^ 3 := by field_simp; ring
  rw [← eq]
  refine e.congr_of_eventuallyEq ?_
  filter_upwards [hs.continuousAt.eventually (lt_mem_nhds h)] with a ha
  simp [normalize, max_eq_left ha.le, div_eq_inv_mul]

theorem short_slope {δ : ℝ} {x : ℝ → Fin D → ℝ} {u : Fin D → ℝ}
    (hx : ∀ i, HasDerivAt (fun a => x a i) (u i) t)
    (h : √(x t ⬝ᵥ x t) < δ) (i : Fin D) :
    HasDerivAt (fun a => normalize δ (x a) i) (u i / δ) t := by
  have hc := (dot_slope hx hx).continuousAt.sqrt
  refine ((hx i).div_const δ).congr_of_eventuallyEq ?_
  filter_upwards [hc.eventually (gt_mem_nhds h)] with a ha
  simp [normalize, max_eq_right ha.le, div_eq_inv_mul]

theorem radial {δ : ℝ} (x : Fin D → ℝ) (hd : 0 < δ) (hx : δ < √(x ⬝ᵥ x))
    (F : (Fin D → ℝ) → ℝ) :
    HasDerivAt (fun a : ℝ => F (normalize δ (a • x))) 0 1 := by
  refine (hasDerivAt_const 1 (F (normalize δ x))).congr_of_eventuallyEq ?_
  have h : δ < (1 : ℝ) * √(x ⬝ᵥ x) := by simpa
  filter_upwards [(continuousAt_id.mul continuousAt_const).eventually (lt_mem_nhds h)] with a ha
  have hp : 0 < a := pos_of_mul_pos_left (hd.trans ha) (sqrt_nonneg _)
  rw [rescale hp x hx.le ha.le]

/-- At coincident unit directions every tangent variation of their similarity
is stationary, even for different perturbations of the two rows. -/
theorem aligned {x y : ℝ → Fin D → ℝ} {u v : Fin D → ℝ}
    (hx : ∀ i, HasDerivAt (fun a => x a i) (u i) t)
    (hy : ∀ i, HasDerivAt (fun a => y a i) (v i) t)
    (ex : ∀ᶠ a in nhds t, x a ⬝ᵥ x a = 1) (ey : ∀ᶠ a in nhds t, y a ⬝ᵥ y a = 1)
    (h : x t = y t) : HasDerivAt (fun a => x a ⬝ᵥ y a) 0 t := by
  have tx := (dot_slope hx hx).unique ((hasDerivAt_const t 1).congr_of_eventuallyEq ex)
  have ty := (dot_slope hy hy).unique ((hasDerivAt_const t 1).congr_of_eventuallyEq ey)
  convert dot_slope hx hy using 1
  rw [dotProduct_comm (x t) u, h] at tx
  rw [dotProduct_comm v (y t)] at ty
  rw [h]
  linarith

end LogCoupling

theorem coherence_slope (G : Finset (Fin V)) {Z : ℝ → Fin B → Fin V → Fin D → ℝ}
    {H : Fin B → Fin V → Fin D → ℝ}
    (h : ∀ i v j, HasDerivAt (fun a => Z a i v j) (H i v j) t) :
    HasDerivAt (fun a => coherence G (Z a))
      (((∑ i, ∑ u ∈ G, ∑ v ∈ univ.erase u, (H i v ⬝ᵥ Z t i u + Z t i v ⬝ᵥ H i u)) /
        (B * G.card * ((V : ℝ) - 1))) / 2) t := by
  have pair (i : Fin B) (v u : Fin V) := dot_slope (x := fun a => Z a i v)
    (y := fun a => Z a i u) (h i v) (h i u)
  exact (((HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun u _ =>
    HasDerivAt.fun_sum fun v _ => pair i v u).div_const _).const_add 1).div_const _

namespace CCPR

theorem m2_slope {X : ℝ → Matrix (Fin B) (Fin D) ℝ} {H : Matrix (Fin B) (Fin D) ℝ}
    (h : ∀ i j, HasDerivAt (fun a => X a i j) (H i j) t) :
    HasDerivAt (fun a => m2 (X a))
      ((∑ i, ∑ j ∈ univ.erase i, 2 * (X t i ⬝ᵥ X t j) *
        (H i ⬝ᵥ X t j + X t i ⬝ᵥ H j)) / (B * ((B : ℝ) - 1))) t := by
  unfold m2
  apply HasDerivAt.div_const
  refine HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => ?_
  simpa using (dot_slope (x := fun a => X a i) (y := fun a => X a j) (h i) (h j)).fun_pow 2

end CCPR

namespace InfoNCE

variable (a : Fin V × Fin B) {s : ℝ → Fin V × Fin B → ℝ} {h : Fin V × Fin B → ℝ}

theorem row_slope (hv : 2 ≤ V) (hs : ∀ j, HasDerivAt (fun r => s r j) (h j) t) :
    HasDerivAt (fun r => row a (s r))
      ((∑ j ∈ univ.erase a, exp (s t j) / partition a (s t) * h j) -
        (∑ j ∈ positives a, h j) / (V - 1 : ℝ)) t := by
  simp_rw [row_eq a _ hv, div_mul_eq_mul_div, ← sum_div]
  exact ((HasDerivAt.fun_sum fun j _ => (hs j).exp).log (partition_pos a _ hv).ne').sub
    ((HasDerivAt.fun_sum fun j _ => hs j).div_const _)

/-- For a non-self index j the ratio is its softmax probability. -/
theorem softmax_slope (hv : 2 ≤ V) (hs : ∀ j, HasDerivAt (fun r => s r j) (h j) t)
    (j : Fin V × Fin B) :
    let w k := exp (s t k) / partition a (s t)
    HasDerivAt (fun r => exp (s r j) / partition a (s r))
      (w j * (h j - ∑ k ∈ univ.erase a, w k * h k)) t := by
  intro w
  have hp := (partition_pos a (s t) hv).ne'
  have hd : HasDerivAt (fun r => partition a (s r))
      (∑ k ∈ univ.erase a, exp (s t k) * h k) t := HasDerivAt.fun_sum fun k _ => (hs k).exp
  convert ((hs j).exp.fun_div hd hp) using 1
  simp only [w, div_mul_eq_mul_div, ← sum_div]
  field_simp

/-- Independent, temperature-scaled logits. Self is excluded in every dot product. -/
def conditional (z : Fin V × Fin B → ℝ) (j : Fin V × Fin B) :=
  weight a z j / positiveMass a z

def negGrad (z : Fin V × Fin B → ℝ) (j : Fin V × Fin B) :=
  weight a z j - if j ∈ positives a then conditional a z j else 0

def imbGrad (z : Fin V × Fin B → ℝ) (j : Fin V × Fin B) :=
  if j ∈ positives a then conditional a z j - 1 / (V - 1 : ℝ) else 0

theorem split_slopes (hv : 2 ≤ V) (hs : ∀ j, HasDerivAt (fun r => s r j) (h j) t) :
    HasDerivAt (fun r => -log (positiveMass a (s r)))
      (∑ j ∈ univ.erase a, negGrad a (s t) j * h j) t ∧
    HasDerivAt (fun r => imbalance a (s r))
      (∑ j ∈ univ.erase a, imbGrad a (s t) j * h j) t := by
  have hm := (mass_bounds a (s t) hv).1
  have restrict (f : Fin V × Fin B → ℝ) :
      (∑ j ∈ univ.erase a, (if j ∈ positives a then f j else 0) * h j) =
        ∑ j ∈ positives a, f j * h j := by
    simp only [ite_mul, zero_mul, ← sum_filter]
    rw [show (univ.erase a).filter (fun j => j ∈ positives a) = positives a by
      ext; simp [positives]]
  have hn : HasDerivAt (fun r => -log (positiveMass a (s r)))
      (∑ j ∈ univ.erase a, negGrad a (s t) j * h j) t := by
    have dm : HasDerivAt (fun r => positiveMass a (s r))
        (∑ j ∈ positives a, weight a (s t) j *
          (h j - ∑ k ∈ univ.erase a, weight a (s t) k * h k)) t :=
      HasDerivAt.fun_sum fun j _ => softmax_slope a hv hs j
    convert (dm.log hm.ne').neg using 1
    simp only [negGrad, sub_mul, sum_sub_distrib, restrict, conditional, div_mul_eq_mul_div,
      ← sum_div, mul_sub, ← sum_mul]
    unfold positiveMass at hm ⊢
    field_simp
    ring
  refine ⟨hn, ?_⟩
  have eq (r) : imbalance a (s r) = row a (s r) - log (V - 1 : ℝ) - -log (positiveMass a (s r)) := by
    rw [row_excess_eq_kl a (s r) hv, split_kl a (s r) hv]; ring
  simp_rw [eq]
  convert ((row_slope a hv hs).sub_const (log (V - 1 : ℝ))).sub hn using 1
  simp only [imbGrad, negGrad, sub_mul, sum_sub_distrib, restrict, weight, one_div, ← mul_sum]
  ring

variable (z : Fin V × Fin B → ℝ)

theorem grad_split (j : Fin V × Fin B) :
    negGrad a z j + imbGrad a z j = weight a z j -
      if j ∈ positives a then 1 / (V - 1 : ℝ) else 0 := by
  unfold negGrad imbGrad
  split <;> ring

theorem conflict (hv : 2 ≤ V) :
    (∑ j ∈ univ.erase a, negGrad a z j * imbGrad a z j) =
      -(1 - positiveMass a z) * (∑ j ∈ univ.erase a, imbGrad a z j ^ 2) := by
  have hm := (mass_bounds a z hv).1
  have hc : ∑ j ∈ univ.erase a, imbGrad a z j = 0 := by
    have hv' : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
    unfold imbGrad
    rw [← sum_filter, show (univ.erase a).filter (fun j => j ∈ positives a) = positives a by
      ext; simp [positives]]
    simp only [sum_sub_distrib, conditional, ← sum_div, sum_const, positive_count,
      nsmul_eq_mul, Nat.cast_sub (show 1 ≤ V by omega), Nat.cast_one]
    unfold positiveMass at hm ⊢
    field_simp
    ring
  have e (j) : negGrad a z j * imbGrad a z j =
      -(1 - positiveMass a z) * (imbGrad a z j ^ 2 + 1 / (V - 1 : ℝ) * imbGrad a z j) := by
    unfold negGrad imbGrad conditional
    split
    · field_simp
      ring
    · ring
  simp only [e, ← mul_sum, sum_add_distrib, hc, mul_zero, add_zero]

/-- Negate the two projections to obtain changes along the total descent direction. -/
theorem descent (hv : 2 ≤ V) :
    let A := negGrad a z
    let C := imbGrad a z
    let m := positiveMass a z
    let bSq := ∑ j ∈ univ.erase a, C j ^ 2
    (∑ j ∈ univ.erase a, A j * C j) ≤ 0 ∧
    (∑ j ∈ univ.erase a, (A j + C j) * A j) =
      (∑ j ∈ univ.erase a, A j ^ 2) - (1-m) * bSq ∧
    (∑ j ∈ univ.erase a, (A j + C j) * C j) = m * bSq := by
  dsimp only
  simp only [add_mul, sum_add_distrib, mul_comm (imbGrad a z _) (negGrad a z _),
    ← sq, conflict a z hv]
  refine ⟨mul_nonpos_of_nonpos_of_nonneg (by linarith [(mass_bounds a z hv).2])
    (sum_nonneg fun _ _ => sq_nonneg _), ?_, ?_⟩ <;> ring

theorem batch_imbalance_descent (hv : 2 ≤ V)
    (scores : Fin V × Fin B → Fin V × Fin B → ℝ) :
    let A i := negGrad i (scores i)
    let C i := imbGrad i (scores i)
    let energy i := ∑ j ∈ univ.erase i, C i j ^ 2
    (∑ i, ∑ j ∈ univ.erase i, (A i j + C i j) * C i j) / (∑ i, energy i) =
      (∑ i, positiveMass i (scores i) * energy i) / (∑ i, energy i) := by
  dsimp only
  simp_rw [fun i => (descent i (scores i) hv).2.2]

theorem norm_ratios {x y : ℝ} (hx : 0 < x) (hy : 0 < y) (d : ℝ) :
    let ρ := y / x
    let c := d / (x * y)
    (x^2 + d) / x^2 = 1 + ρ*c ∧ (y^2 + d) / y^2 = 1 + c/ρ := by
  dsimp only
  constructor <;> field_simp

theorem two_view_grad (i j : Fin 2 × Fin B) (scores : Fin 2 × Fin B → ℝ) :
    imbGrad i scores j = 0 := by
  obtain ⟨p, hp⟩ := card_eq_one.mp (positive_count i)
  have hw : 0 < weight i scores p := div_pos (exp_pos _) (partition_pos i scores (by decide))
  by_cases hj : j = p
  · subst j
    norm_num [imbGrad, conditional, positiveMass, hp, hw.ne']
  · simp [imbGrad, hp, hj]

end InfoNCE

namespace Covariance

variable {A N T : ℝ → Mat D} {H P Q : Mat D}

/-- Differentiate the determinant by replacing one column at a time.
No invertibility or eigenvalue simplicity is needed. -/
theorem det_slope (h : ∀ i j, HasDerivAt (fun a => A a i j) (H i j) t) :
    HasDerivAt (fun a => (A a).det) (trace ((A t).adjugate * H)) t := by
  have e (j : Fin D) : ((A t).adjugate * H) j j =
      ((A t).updateCol j (fun i => H i j)).det := by
    rw [← cramer_apply, cramer_eq_adjugate_mulVec]
    rfl
  simp only [trace, diag_apply, e, det_apply']
  rw [sum_comm]
  refine HasDerivAt.fun_sum fun σ _ => ?_
  rw [← mul_sum]
  apply HasDerivAt.const_mul
  convert (HasDerivAt.fun_finsetProd (u := univ) (fun j _ => h (σ j) j)) using 1
  refine sum_congr rfl fun j _ => ?_
  rw [← prod_erase_mul _ _ (mem_univ j), updateCol_self, smul_eq_mul]
  congr 1
  exact prod_congr rfl fun k hk => updateCol_ne (mem_erase.mp hk).1

theorem logdet_slope (h : ∀ i j, HasDerivAt (fun a => A a i j) (H i j) t)
    (ha : (A t).det ≠ 0) :
    HasDerivAt (fun a => log (A a).det) (trace ((A t)⁻¹ * H)) t := by
  rw [Matrix.inv_def, Ring.inverse_eq_inv, Matrix.smul_mul, trace_smul, smul_eq_mul,
    ← div_eq_inv_mul]
  exact (det_slope h).log ha

theorem snr_slope (hn : ∀ i j, HasDerivAt (fun a => N a i j) (P i j) t)
    (ht : ∀ i j, HasDerivAt (fun a => T a i j) (Q i j) t)
    (hN : (N t).det ≠ 0) (hT : (T t).det ≠ 0) :
    HasDerivAt (fun a => logDet (N a) (T a))
      ((trace ((N t)⁻¹ * P) - trace ((T t)⁻¹ * Q)) / (2 * D)) t := by
  refine (((logdet_slope hn hN).sub (logdet_slope ht hT)).div_const _).congr_of_eventuallyEq ?_
  filter_upwards [(det_slope hn).continuousAt.eventually_ne hN,
    (det_slope ht).continuousAt.eventually_ne hT] with a n m
  rw [logDet, log_div m n, neg_sub]
  rfl

/-- The derivative of the solve follows by differentiating T X = N.
Cramer's formula supplies differentiability locally. -/
theorem mmse_slope (hn : ∀ i j, HasDerivAt (fun a => N a i j) (P i j) t)
    (ht : ∀ i j, HasDerivAt (fun a => T a i j) (Q i j) t) (hT : (T t).det ≠ 0) :
    HasDerivAt (fun a => mmse (N a) (T a))
      (trace ((T t)⁻¹ * (P - Q * ((T t)⁻¹ * N t))) / D) t := by
  let X (a : ℝ) := (T a)⁻¹ * N a
  let Y : Mat D := of fun i j => deriv (fun a => X a i j) t
  have slope (i j) : HasDerivAt (fun a => X a i j) (Y i j) t := by
    let C (a : ℝ) := (T a).updateCol i (fun k => N a k j)
    have e (a) : X a i j = (T a).det⁻¹ * (C a).det := by
      unfold C
      rw [← cramer_apply, cramer_eq_adjugate_mulVec]
      unfold X
      rw [Matrix.inv_def, Ring.inverse_eq_inv, Matrix.smul_mul, Matrix.smul_apply]
      rfl
    have hc (k l) : HasDerivAt (fun a => C a k l)
        (Q.updateCol i (fun r => P r j) k l) t := by
      by_cases h : l = i
      · subst l
        simpa [C] using hn k j
      · simpa only [C, updateCol_ne h] using ht k l
    apply DifferentiableAt.hasDerivAt
    simp_rw [e]
    exact (((det_slope ht).inv hT).fun_mul (det_slope hc)).differentiableAt
  have prod : Q * X t + T t * Y = P := by
    ext i j
    have hd : HasDerivAt (fun a => (T a * X a) i j) ((Q * X t + T t * Y) i j) t := by
      simp only [Matrix.add_apply, Matrix.mul_apply, ← sum_add_distrib]
      exact HasDerivAt.fun_sum fun k _ => (ht i k).fun_mul (slope k j)
    apply HasDerivAt.unique _ (hn i j)
    refine hd.congr_of_eventuallyEq ?_
    filter_upwards [(det_slope ht).continuousAt.eventually_ne hT] with a ha
    unfold X
    rw [← Matrix.mul_assoc, mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr ha),
      Matrix.one_mul]
  have sol : (T t)⁻¹ * (P - Q * X t) = Y := by
    rw [← prod, add_sub_cancel_left, ← Matrix.mul_assoc,
      nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr hT), Matrix.one_mul]
  change HasDerivAt (fun a => trace (X a) / D) (trace ((T t)⁻¹ * (P - Q * X t)) / D) t
  rw [sol]
  exact (HasDerivAt.fun_sum fun i _ => slope i i).div_const _

/-- The trace target remains live. The noise path holds shrinkage fixed,
but can include a differentiable jitter path. -/
theorem noise_slope (ha : ∀ i j, HasDerivAt (fun a => A a i j) (H i j) t)
    (α : ℝ) {e : ℝ → ℝ} {de : ℝ} (he : HasDerivAt e de t) (i j : Fin D) :
    HasDerivAt (fun a => noise (A a) α (e a) i j) (noise H α de i j) t := by
  have tr : HasDerivAt (fun a => trace (A a)) H.trace t :=
    HasDerivAt.fun_sum fun k _ => ha k k
  exact (((ha i j).const_mul (1 - α)).add
    (((tr.div_const D).const_mul α).mul_const ((1 : Mat D) i j))).add
      (he.mul_const ((1 : Mat D) i j))

/-- Per-mode slopes of the two spectral sums. -/
theorem mode_slopes {g : ℝ} (hg : 0 ≤ g) (D : ℕ) :
    HasDerivAt (fun r : ℝ => (1 + r)⁻¹ / D) (-1 / (D * (1 + g) ^ 2)) g ∧
    HasDerivAt (fun r : ℝ => -log (1 + r) / (2 * D)) (-1 / (2 * D * (1 + g))) g := by
  have h := (hasDerivAt_id' g).const_add 1
  have hp : 1 + g ≠ 0 := by positivity
  constructor
  · convert (h.inv hp).div_const (D : ℝ) using 1
    simp only [div_eq_mul_inv, _root_.mul_inv_rev]
    ring
  · convert (h.log hp).neg.div_const (2 * (D : ℝ)) using 1
    simp only [div_eq_mul_inv, _root_.mul_inv_rev]
    ring

theorem zero_scatter_slope {X : ℝ → Matrix (Fin B) (Fin D) ℝ}
    {U : Matrix (Fin B) (Fin D) ℝ} (hx : ∀ i j, HasDerivAt (fun a => X a i j) (U i j) t)
    (hz : X t = 0) (d : ℝ) (i j : Fin D) :
    HasDerivAt (fun a => scatter (X a) d i j) 0 t := by
  have h (k) : HasDerivAt (fun a => X a k i * X a k j) 0 t := by
    simpa [hz] using (hx k i).fun_mul (hx k j)
  simpa [scatter, Matrix.mul_apply] using
    (HasDerivAt.fun_sum (u := univ) fun k _ => h k).const_mul d⁻¹

/-- When the signal and its first variation vanish, any common noise
variation cancels. This applies to identical centroids since S is quadratic. -/
theorem no_signal_slope (hn : ∀ i j, HasDerivAt (fun a => N a i j) (P i j) t)
    (ht : ∀ i j, HasDerivAt (fun a => T a i j) (P i j) t)
    (hN : (N t).det ≠ 0) (he : T t = N t) :
    HasDerivAt (fun a => mmse (N a) (T a)) 0 t ∧
    HasDerivAt (fun a => logDet (N a) (T a)) 0 t := by
  have hT : (T t).det ≠ 0 := by rw [he]; exact hN
  constructor
  · simpa [he, nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr hN)] using mmse_slope hn ht hT
  · simpa [he] using snr_slope hn ht hN hT

end Covariance
end StableSSL
