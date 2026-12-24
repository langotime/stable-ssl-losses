module

public import StableSSL.InfoNCE
public import StableSSL.LogCoupling
public import StableSSL.Covariance
public import StableSSL.SIGReg
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.MeanValue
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

/-- Separated directional trace derivative of MMSE with respect to N and S_B for T = N + S_B.
For symmetric N and S_B, the Frobenius gradients are dL/dN = T⁻¹ S_B T⁻¹ / D and
dL/dS_B = -T⁻¹ N T⁻¹ / D. -/
theorem mmse_split_slope {S : ℝ → Mat D} {R : Mat D}
    (hn : ∀ i j, HasDerivAt (fun a => N a i j) (P i j) t)
    (hs : ∀ i j, HasDerivAt (fun a => S a i j) (R i j) t)
    (hT : (N t + S t).det ≠ 0) :
    let T := N t + S t
    HasDerivAt (fun a => mmse (N a) (N a + S a))
      ((trace (T⁻¹ * S t * T⁻¹ * P) - trace (T⁻¹ * N t * T⁻¹ * R)) / D) t := by
  intro T
  have ht : ∀ i j, HasDerivAt (fun a => (N a + S a) i j) ((P + R) i j) t :=
    fun i j => (hn i j).add (hs i j)
  have hunit : IsUnit T.det := isUnit_iff_ne_zero.mpr hT
  have hsub : (1 : Mat D) - T⁻¹ * N t = T⁻¹ * S t := by
    have h1 : T⁻¹ * T = 1 := nonsing_inv_mul _ hunit
    have h2 : T⁻¹ * (N t + S t) = T⁻¹ * N t + T⁻¹ * S t := Matrix.mul_add _ _ _
    dsimp only [T] at h1 h2 ⊢
    rw [h2] at h1
    rw [← h1, add_sub_cancel_left]
  convert mmse_slope hn ht hT using 1
  congr 1
  rw [Matrix.add_mul, sub_add_eq_sub_sub, Matrix.mul_sub, Matrix.mul_sub, trace_sub, trace_sub]
  have hP : trace (T⁻¹ * P) - trace (T⁻¹ * (P * (T⁻¹ * N t))) =
      trace (T⁻¹ * S t * T⁻¹ * P) := by
    rw [← Matrix.mul_assoc T⁻¹ P (T⁻¹ * N t), trace_mul_comm (T⁻¹ * P) (T⁻¹ * N t),
      ← Matrix.mul_assoc (T⁻¹ * N t) T⁻¹ P, ← trace_sub, ← Matrix.sub_mul]
    have hmid : T⁻¹ - T⁻¹ * N t * T⁻¹ = T⁻¹ * S t * T⁻¹ := by
      calc T⁻¹ - T⁻¹ * N t * T⁻¹
        _ = (1 - T⁻¹ * N t) * T⁻¹ := by rw [Matrix.sub_mul, Matrix.one_mul]
        _ = T⁻¹ * S t * T⁻¹ := by rw [hsub]
    rw [hmid]
  have hR : trace (T⁻¹ * (R * (T⁻¹ * N t))) = trace (T⁻¹ * N t * T⁻¹ * R) := by
    rw [← Matrix.mul_assoc T⁻¹ R (T⁻¹ * N t), trace_mul_comm (T⁻¹ * R) (T⁻¹ * N t)]
    simp only [Matrix.mul_assoc]
  rw [hP, hR]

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

namespace SIGReg

private theorem cos_scale_deriv (x : ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => cos (t * (s * x))) (-(t * x * sin (t * (a * x)))) a := by
  have hlin : HasDerivAt (fun s : ℝ => t * (s * x)) (t * x) a := by
    simpa [mul_assoc] using ((hasDerivAt_id' a).mul_const x).const_mul t
  convert hlin.cos using 1
  ring

private theorem sin_scale_deriv (x : ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => sin (t * (s * x))) (t * x * cos (t * (a * x))) a := by
  have hlin : HasDerivAt (fun s : ℝ => t * (s * x)) (t * x) a := by
    simpa [mul_assoc] using ((hasDerivAt_id' a).mul_const x).const_mul t
  convert hlin.sin using 1
  ring

theorem re_slope (x : Fin B → ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => re (s • x) t)
      (-(t * ∑ i, x i * sin (t * (a * x i))) / B) a := by
  have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) => cos_scale_deriv (x i) t a
  unfold re
  convert hsum.div_const (B : ℝ) using 1
  simp only [sum_neg_distrib, mul_assoc, ← mul_sum]

theorem im_slope (x : Fin B → ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => im (s • x) t)
      ((t * ∑ i, x i * cos (t * (a * x i))) / B) a := by
  have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) => sin_scale_deriv (x i) t a
  unfold im
  convert hsum.div_const (B : ℝ) using 1
  simp only [mul_assoc, ← mul_sum]

def pluginDeriv (x : Fin B → ℝ) (t a : ℝ) : ℝ :=
  B * (2 * (re (a • x) t - phi t) * (-(t * ∑ i, x i * sin (t * (a * x i))) / B) +
    2 * im (a • x) t * ((t * ∑ i, x i * cos (t * (a * x i))) / B)) * phi t

def rawDeriv (x : Fin B → ℝ) (t a : ℝ) : ℝ :=
  ((B * (2 * re (a • x) t * (-(t * ∑ i, x i * sin (t * (a * x i))) / B) +
      2 * im (a • x) t * ((t * ∑ i, x i * cos (t * (a * x i))) / B)) / (B - 1 : ℝ)) -
    2 * (-(t * ∑ i, x i * sin (t * (a * x i))) / B) * phi t) * phi t

theorem plugin_hasDerivAt (x : Fin B → ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => plugin (s • x) t) (pluginDeriv x t a) a := by
  have hre := re_slope x t a
  have him := im_slope x t a
  have h1 := ((hre.sub_const (phi t)).fun_pow 2)
  have h2 := him.fun_pow 2
  unfold plugin
  convert ((h1.fun_add h2).const_mul (B : ℝ)).mul_const (phi t) using 1
  unfold pluginDeriv
  norm_num

theorem raw_hasDerivAt (x : Fin B → ℝ) (t a : ℝ) :
    HasDerivAt (fun s : ℝ => raw (s • x) t) (rawDeriv x t a) a := by
  have hre := re_slope x t a
  have him := im_slope x t a
  have hu2 : HasDerivAt (fun s : ℝ => u2 (s • x) t)
      (B * (2 * re (a • x) t * (-(t * ∑ i, x i * sin (t * (a * x i))) / B) +
        2 * im (a • x) t * ((t * ∑ i, x i * cos (t * (a * x i))) / B)) / (B - 1 : ℝ)) a := by
    have hsq := (hre.fun_pow 2).fun_add (him.fun_pow 2)
    unfold u2
    convert ((hsq.const_mul (B : ℝ)).sub_const 1).div_const (B - 1 : ℝ) using 1
    norm_num
  have hlin := (hre.const_mul 2).mul_const (phi t)
  unfold raw rawDeriv
  exact ((hu2.fun_sub hlin).add_const (phi t ^ 2)).mul_const (phi t)

/-- Both Epps–Pulley integrands are stationary at the origin along every scaling ray. -/
theorem zero_slope (x : Fin B → ℝ) (t : ℝ) :
    HasDerivAt (fun a : ℝ => plugin (a • x) t) 0 0 ∧
    HasDerivAt (fun a : ℝ => raw (a • x) t) 0 0 := by
  constructor
  · convert plugin_hasDerivAt x t 0 using 1
    simp [pluginDeriv, im]
  · convert raw_hasDerivAt x t 0 using 1
    simp [rawDeriv, im]

/-- Even at a nonzero constant collapse c, every centered dispersion perturbation
has zero first-order Epps–Pulley derivative. -/
theorem const_dispersion_slope (c : ℝ) {δ : Fin B → ℝ} (hδ : ∑ i, δ i = 0) (t : ℝ) :
    HasDerivAt (fun a : ℝ => plugin (fun i => c + a * δ i) t) 0 0 ∧
    HasDerivAt (fun a : ℝ => raw (fun i => c + a * δ i) t) 0 0 := by
  have hlin (i : Fin B) : HasDerivAt (fun a : ℝ => t * (c + a * δ i)) (t * δ i) 0 := by
    simpa [mul_assoc] using (((hasDerivAt_id' (0 : ℝ)).mul_const (δ i)).const_add c).const_mul t
  have hre : HasDerivAt (fun a : ℝ => re (fun i => c + a * δ i) t) 0 0 := by
    have hs := HasDerivAt.fun_sum fun i (_ : i ∈ univ) => (hlin i).cos
    unfold re
    convert hs.div_const (B : ℝ) using 1
    have hfactor : (∑ i, -sin (t * (c + 0 * δ i)) * (t * δ i)) =
        -(sin (t * c) * t) * ∑ i, δ i := by
      simp only [zero_mul, add_zero, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [hfactor, hδ, mul_zero, zero_div]
  have him : HasDerivAt (fun a : ℝ => im (fun i => c + a * δ i) t) 0 0 := by
    have hs := HasDerivAt.fun_sum fun i (_ : i ∈ univ) => (hlin i).sin
    unfold im
    convert hs.div_const (B : ℝ) using 1
    have hfactor : (∑ i, cos (t * (c + 0 * δ i)) * (t * δ i)) =
        (cos (t * c) * t) * ∑ i, δ i := by
      simp only [zero_mul, add_zero, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [hfactor, hδ, mul_zero, zero_div]
  constructor
  · have hp := ((((hre.sub_const (phi t)).fun_pow 2).fun_add (him.fun_pow 2)).const_mul (B : ℝ)).mul_const (phi t)
    unfold plugin
    simpa using hp
  · have hu2 := ((((hre.fun_pow 2).fun_add (him.fun_pow 2)).const_mul (B : ℝ)).sub_const 1).div_const (B - 1 : ℝ)
    have hr := (((hu2.fun_sub ((hre.const_mul 2).mul_const (phi t))).add_const (phi t ^ 2)).mul_const (phi t))
    unfold raw u2
    simpa using hr

/-- Exact second derivative of the plug-in Epps–Pulley integrand at zero:
mean offset curves upward, while dispersion curves downward. -/
theorem plugin_second_deriv (hb : 0 < B) (x : Fin B → ℝ) (t : ℝ) :
    let μ := (∑ i, x i) / B
    let v := (∑ i, (x i - μ) ^ 2) / B
    HasDerivAt (pluginDeriv x t)
      (2 * B * t ^ 2 * phi t * (phi t * μ ^ 2 - (1 - phi t) * v)) 0 := by
  intro μ v
  have hB : (B : ℝ) ≠ 0 := by positivity
  have hre0 : re ((0 : ℝ) • x) t = 1 := by
    simp [re, sum_const, card_univ, Fintype.card_fin, hB]
  have him0 : im ((0 : ℝ) • x) t = 0 := by simp [im]
  have hre_d0 : HasDerivAt (fun s : ℝ => re (s • x) t) 0 0 := by
    simpa using re_slope x t 0
  have him_d0 : HasDerivAt (fun s : ℝ => im (s • x) t) (t * μ) 0 := by
    convert im_slope x t 0 using 1
    simp [μ, mul_div_assoc]
  have hre_dd0 :
      HasDerivAt (fun a : ℝ => -(t * ∑ i, x i * sin (t * (a * x i))) / B)
        (-(t ^ 2 * ((∑ i, x i ^ 2) / B))) 0 := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) =>
      (sin_scale_deriv (x i) t 0).const_mul (x i)
    convert ((hsum.const_mul t).neg).div_const (B : ℝ) using 1
    simp only [zero_mul, mul_zero, cos_zero, mul_one]
    have hsq : (∑ i, x i * (t * x i)) = t * ∑ i, x i ^ 2 := by
      rw [mul_sum]
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [hsq]
    ring
  have him_dd0 :
      HasDerivAt (fun a : ℝ => (t * ∑ i, x i * cos (t * (a * x i))) / B) 0 0 := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) =>
      (cos_scale_deriv (x i) t 0).const_mul (x i)
    convert (hsum.const_mul t).div_const (B : ℝ) using 1
    simp
  have hterm1 := ((hre_d0.sub_const (phi t)).const_mul 2).fun_mul hre_dd0
  have hterm2 := (him_d0.const_mul 2).fun_mul him_dd0
  have hcomb := ((hterm1.fun_add hterm2).const_mul (B : ℝ)).mul_const (phi t)
  have henergy : (∑ i, x i ^ 2) / B = v + μ ^ 2 := by
    simpa [v, μ] using mse_anchor x 0 hb
  have hre_val : -(t * ∑ i, x i * sin (t * ((0 : ℝ) * x i))) / B = 0 := by simp
  have him_val : (t * ∑ i, x i * cos (t * ((0 : ℝ) * x i))) / B = t * μ := by
    simp [μ, mul_div_assoc]
  unfold pluginDeriv
  convert hcomb using 1
  rw [hre0, him0, hre_val, him_val, henergy]
  ring

/-- Exact second derivative of the off-diagonal U-statistic integrand at zero. -/
theorem raw_second_deriv (hb : 2 ≤ B) (x : Fin B → ℝ) (t : ℝ) :
    let μ := (∑ i, x i) / B
    let v := (∑ i, (x i - μ) ^ 2) / B
    HasDerivAt (rawDeriv x t)
      (2 * t ^ 2 * phi t * (phi t * μ ^ 2 - ((B : ℝ) / (B - 1 : ℝ) - phi t) * v)) 0 := by
  intro μ v
  have hb0 : 0 < B := by omega
  have hB : (B : ℝ) ≠ 0 := by positivity
  have hB1 : (B - 1 : ℝ) ≠ 0 := by
    have : (1 : ℝ) < B := by exact_mod_cast (show 1 < B by omega)
    linarith
  have hre0 : re ((0 : ℝ) • x) t = 1 := by
    simp [re, sum_const, card_univ, Fintype.card_fin, hB]
  have him0 : im ((0 : ℝ) • x) t = 0 := by simp [im]
  have hre_d0 : HasDerivAt (fun s : ℝ => re (s • x) t) 0 0 := by
    simpa using re_slope x t 0
  have him_d0 : HasDerivAt (fun s : ℝ => im (s • x) t) (t * μ) 0 := by
    convert im_slope x t 0 using 1
    simp [μ, mul_div_assoc]
  have hre_dd0 :
      HasDerivAt (fun a : ℝ => -(t * ∑ i, x i * sin (t * (a * x i))) / B)
        (-(t ^ 2 * ((∑ i, x i ^ 2) / B))) 0 := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) =>
      (sin_scale_deriv (x i) t 0).const_mul (x i)
    convert ((hsum.const_mul t).neg).div_const (B : ℝ) using 1
    simp only [zero_mul, mul_zero, cos_zero, mul_one]
    have hsq : (∑ i, x i * (t * x i)) = t * ∑ i, x i ^ 2 := by
      rw [mul_sum]
      refine sum_congr rfl fun i _ => ?_
      ring
    rw [hsq]
    ring
  have him_dd0 :
      HasDerivAt (fun a : ℝ => (t * ∑ i, x i * cos (t * (a * x i))) / B) 0 0 := by
    have hsum := HasDerivAt.fun_sum fun i (_ : i ∈ univ) =>
      (cos_scale_deriv (x i) t 0).const_mul (x i)
    convert (hsum.const_mul t).div_const (B : ℝ) using 1
    simp
  have hterm1 := (hre_d0.const_mul 2).fun_mul hre_dd0
  have hterm2 := (him_d0.const_mul 2).fun_mul him_dd0
  have hu2 := ((hterm1.fun_add hterm2).const_mul (B : ℝ)).div_const (B - 1 : ℝ)
  have hlin := (hre_dd0.const_mul 2).mul_const (phi t)
  have hcomb := (hu2.fun_sub hlin).mul_const (phi t)
  have henergy : (∑ i, x i ^ 2) / B = v + μ ^ 2 := by
    simpa [v, μ] using mse_anchor x 0 hb0
  have hre_val : -(t * ∑ i, x i * sin (t * ((0 : ℝ) * x i))) / B = 0 := by simp
  have him_val : (t * ∑ i, x i * cos (t * ((0 : ℝ) * x i))) / B = t * μ := by
    simp [μ, mul_div_assoc]
  unfold rawDeriv
  convert hcomb using 1
  rw [hre0, him0, hre_val, him_val, henergy]
  field_simp [hB1]
  ring

private theorem strict_local_min_zero {f f' : ℝ → ℝ} {d2 : ℝ}
    (hf : ∀ a, HasDerivAt f (f' a) a) (h0 : f' 0 = 0)
    (hd2 : HasDerivAt f' d2 0) (hpos : 0 < d2) :
    ∃ ε > 0, ∀ a, a ≠ 0 → |a| < ε → f 0 < f a := by
  have hslope := hd2.tendsto_slope_zero
  rw [h0] at hslope
  have hev : ∀ᶠ a in nhdsWithin (0 : ℝ) {(0 : ℝ)}ᶜ, 0 < a⁻¹ * f' a := by
    filter_upwards [hslope.eventually (lt_mem_nhds hpos)] with a ha
    simpa [smul_eq_mul, sub_zero] using ha
  rcases Metric.mem_nhdsWithin_iff.mp hev with ⟨ε, hε, hmem⟩
  refine ⟨ε, hε, fun a hne habs => ?_⟩
  have hsign (c : ℝ) (hcne : c ≠ 0) (hcabs : |c| < ε) : 0 < c⁻¹ * f' c := by
    apply hmem
    refine ⟨?_, hcne⟩
    simpa [Metric.mem_ball, Real.dist_eq] using hcabs
  rcases lt_or_gt_of_ne hne with hneg | hgt
  · have hcont : ContinuousOn f (Set.Icc a 0) :=
      fun x _ => (hf x).continuousAt.continuousWithinAt
    have hdiff : ∀ x ∈ Set.Ioo a 0, HasDerivAt f (f' x) x := fun x _ => hf x
    rcases exists_hasDerivAt_eq_slope f f' hneg hcont hdiff with ⟨c, ⟨hac, hc0⟩, hslope_c⟩
    have hcabs : |c| < ε := by
      rw [abs_of_neg hc0]
      rw [abs_of_neg hneg] at habs
      linarith
    have hcs := hsign c hc0.ne hcabs
    have hfc : f' c < 0 := by
      have hcinv : c⁻¹ < 0 := inv_lt_zero.mpr hc0
      nlinarith
    have hden : 0 < 0 - a := by linarith
    have hdiff_eq : f 0 - f a = f' c * (0 - a) := by
      rw [hslope_c, div_mul_cancel₀ _ hden.ne']
    nlinarith
  · have hcont : ContinuousOn f (Set.Icc 0 a) :=
      fun x _ => (hf x).continuousAt.continuousWithinAt
    have hdiff : ∀ x ∈ Set.Ioo 0 a, HasDerivAt f (f' x) x := fun x _ => hf x
    rcases exists_hasDerivAt_eq_slope f f' hgt hcont hdiff with ⟨c, ⟨h0c, hca⟩, hslope_c⟩
    have hcabs : |c| < ε := by
      rw [abs_of_pos h0c]
      rw [abs_of_pos hgt] at habs
      linarith
    have hcs := hsign c h0c.ne' hcabs
    have hfc : 0 < f' c := pos_of_mul_pos_right hcs (inv_nonneg.mpr h0c.le)
    have hden : 0 < a - 0 := by linarith
    have hdiff_eq : f a - f 0 = f' c * (a - 0) := by
      rw [hslope_c, div_mul_cancel₀ _ hden.ne']
    nlinarith

private theorem full_hasDerivAt {F F' : ℝ → ℝ → ℝ} {h : ℝ} {n : ℕ} {a : ℝ}
    (hd : ∀ t, HasDerivAt (fun s => F s t) (F' a t) a) :
    HasDerivAt (fun s => full (F s) h n) (full (F' a) h n) a := by
  unfold full
  have hsum :
      HasDerivAt (fun s => ∑ k ∈ Ico 1 n, (F s (-((k : ℝ) * h)) + F s ((k : ℝ) * h)))
        (∑ k ∈ Ico 1 n, (F' a (-((k : ℝ) * h)) + F' a ((k : ℝ) * h))) a :=
    HasDerivAt.fun_sum (u := Ico 1 n) fun k _ => (hd (-((k : ℝ) * h))).fun_add (hd ((k : ℝ) * h))
  exact ((((hd (-(n * h))).fun_add (hd (n * h))).div_const 2).fun_add (hd 0) |>.fun_add hsum).const_mul h

/-- Full SIGReg objective along the scaling ray a ↦ a • Z, with base invariance
cost c_inv = L_inv(Z) and symmetric trapezoid quadrature over [-n*h, n*h]. -/
def rayLoss {M : ℕ} (Z : Fin V → Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (h : ℝ) (n : ℕ) (c_inv l a : ℝ) : ℝ :=
  (1 - l) * c_inv * a ^ 2 +
    l * ((∑ v, (∑ m, full (plugin (a • (Z v *ᵥ W m))) h n) / M) / V)

/-- Exact second derivative of rayLoss at a = 0. When positive, zero is a strict
local minimum along the scaling ray a ↦ a • Z. -/
def rayCurvature {M : ℕ} (Z : Fin V → Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (h : ℝ) (n : ℕ) (c_inv l : ℝ) : ℝ :=
  2 * (1 - l) * c_inv +
    l * ((∑ v, (∑ m, full (fun t =>
      let x := Z v *ᵥ W m
      let μ := (∑ i, x i) / B
      let vx := (∑ i, (x i - μ) ^ 2) / B
      2 * B * t ^ 2 * phi t * (phi t * μ ^ 2 - (1 - phi t) * vx)) h n) / M) / V)

/-- Whenever the quadratic invariance curvature exceeds SIGReg's negative dispersion
curvature at zero, the origin is a strict local minimum along the scaling ray. -/
theorem zero_local_min {M : ℕ} (hb : 0 < B)
    (Z : Fin V → Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (h : ℝ) (n : ℕ) (c_inv l : ℝ)
    (hcurv : 0 < rayCurvature Z W h n c_inv l) :
    ∃ ε > 0, ∀ a, a ≠ 0 → |a| < ε →
      rayLoss Z W h n c_inv l 0 < rayLoss Z W h n c_inv l a := by
  let f' (a : ℝ) :=
    2 * (1 - l) * c_inv * a +
      l * ((∑ v, (∑ m, full (fun t => pluginDeriv (Z v *ᵥ W m) t a) h n) / M) / V)
  have hf (a : ℝ) : HasDerivAt (rayLoss Z W h n c_inv l) (f' a) a := by
    have hinv : HasDerivAt (fun s : ℝ => (1 - l) * c_inv * s ^ 2)
        (2 * (1 - l) * c_inv * a) a := by
      convert ((hasDerivAt_id' a).fun_pow 2).const_mul ((1 - l) * c_inv) using 1
      norm_num
      ring
    have hreg : HasDerivAt
        (fun s : ℝ => l * ((∑ v, (∑ m, full (plugin (s • (Z v *ᵥ W m))) h n) / M) / V))
        (l * ((∑ v, (∑ m, full (fun t => pluginDeriv (Z v *ᵥ W m) t a) h n) / M) / V)) a := by
      refine ((((HasDerivAt.fun_sum fun v _ =>
        (HasDerivAt.fun_sum fun m _ =>
          full_hasDerivAt (F := fun s t => plugin (s • (Z v *ᵥ W m)) t)
            (F' := fun s t => pluginDeriv (Z v *ᵥ W m) t s)
            (fun t => plugin_hasDerivAt (Z v *ᵥ W m) t a)).div_const (M : ℝ)).div_const (V : ℝ))).const_mul l)
    exact hinv.fun_add hreg
  have h0 : f' 0 = 0 := by
    have hpd (x : Fin B → ℝ) (t : ℝ) : pluginDeriv x t 0 = 0 := by
      simp [pluginDeriv, im]
    simp [f', full, hpd]
  have hd2 : HasDerivAt f' (rayCurvature Z W h n c_inv l) 0 := by
    have hinv : HasDerivAt (fun a : ℝ => 2 * (1 - l) * c_inv * a)
        (2 * (1 - l) * c_inv) 0 := by
      simpa using (hasDerivAt_id' (0 : ℝ)).const_mul (2 * (1 - l) * c_inv)
    have hreg : HasDerivAt
        (fun a : ℝ => l * ((∑ v, (∑ m, full (fun t => pluginDeriv (Z v *ᵥ W m) t a) h n) / M) / V))
        (l * ((∑ v, (∑ m, full (fun t =>
          let x := Z v *ᵥ W m
          let μ := (∑ i, x i) / B
          let vx := (∑ i, (x i - μ) ^ 2) / B
          2 * B * t ^ 2 * phi t * (phi t * μ ^ 2 - (1 - phi t) * vx)) h n) / M) / V)) 0 := by
      refine ((((HasDerivAt.fun_sum (u := univ) fun v _ =>
        (HasDerivAt.fun_sum (u := univ) fun m _ =>
          full_hasDerivAt (h := h) (n := n)
            (F := fun s t => pluginDeriv (Z v *ᵥ W m) t s)
            (F' := fun _ t =>
              let x := Z v *ᵥ W m
              let μ := (∑ i, x i) / B
              let vx := (∑ i, (x i - μ) ^ 2) / B
              2 * B * t ^ 2 * phi t * (phi t * μ ^ 2 - (1 - phi t) * vx))
            (fun t => plugin_second_deriv hb (Z v *ᵥ W m) t)).div_const (M : ℝ)).div_const (V : ℝ))).const_mul l)
    exact hinv.fun_add hreg
  exact strict_local_min_zero hf h0 hd2 hcurv

end SIGReg
end StableSSL
