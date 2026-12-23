module

public import StableSSL.Projectors.Pullback
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Task-dependent training directions and a posteriori bounds for actual displacements. -/
@[expose] public noncomputable section
namespace StableSSL.Projectors.Desired

open ContinuousLinearMap

variable {E F M : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup M] [InnerProductSpace ℝ M]

/-- The batch has inputs 1 and -1, predictor θx and labels sx. Only the
label orientation s changes. Update the scalar θ from zero to -t v. -/
def flippedRisk (s θ : ℝ) : ℝ := ((θ - s)^2 + (-θ - -s)^2) / 4

theorem opposite_tasks (v : ℝ) (hv : |v| ≤ 1) :
    let slope := fun s => deriv (fun t : ℝ => flippedRisk s (-(t * v))) 0
    (-1 ≤ slope 1 ∧ (slope 1 = -1 ↔ v = -1)) ∧
    (-1 ≤ slope (-1) ∧ (slope (-1) = -1 ↔ v = 1)) ∧
    ¬ (slope 1 < 0 ∧ slope (-1) < 0) := by
  have h (s : ℝ) : deriv (fun t : ℝ => flippedRisk s (-(t * v))) 0 = s * v := by
    have he : (fun t : ℝ => flippedRisk s (-(t * v))) =
        (fun t : ℝ => (t * v + s)^2 / 2) := by
      ext t
      unfold flippedRisk
      ring
    rw [he]
    have hd := ((((hasDerivAt_id' (0 : ℝ)).mul_const v).add_const s).pow 2).div_const 2
    convert hd.deriv using 1
    norm_num
    ring
  dsimp only
  rw [h, h, one_mul, neg_one_mul]
  obtain ⟨hl, hu⟩ := abs_le.mp hv
  exact ⟨⟨hl, Iff.rfl⟩, ⟨by linarith, neg_inj⟩, by rintro ⟨_, _⟩; linarith⟩

/-- Exact bound and all maximizers for a *feature-gradient* norm budget.
The zero case also covers a trivial feature space. -/
theorem unit_ball (q : F) :
    ‖‖q‖⁻¹ • q‖ ≤ 1 ∧
    ∀ v : F, ‖v‖ ≤ 1 → inner ℝ v q ≤ ‖q‖ ∧
      (inner ℝ v q = ‖q‖ ↔ q = 0 ∨ v = ‖q‖⁻¹ • q) := by
  by_cases hq : q = 0
  · simp [hq]
  have hn := norm_ne_zero_iff.mpr hq
  refine ⟨(norm_smul_inv_norm (𝕜 := ℝ) hq).le, ?_⟩
  intro v hv
  have hc := real_inner_le_norm v q
  refine ⟨hc.trans (mul_le_of_le_one_left (norm_nonneg _) hv), ?_⟩
  rw [or_iff_right hq]
  constructor
  · intro he
    have hu : ‖v‖ = 1 := hv.eq_or_lt.resolve_right fun hlt =>
      (mul_lt_of_lt_one_left (norm_pos_iff.mpr hq) hlt).not_ge (he ▸ hc)
    have ha := inner_eq_norm_mul_iff_real.mp
      (show inner ℝ v q = ‖v‖ * ‖q‖ by rw [hu, one_mul, he])
    rw [hu, one_smul] at ha
    exact ((inv_smul_eq_iff₀ hn).mpr ha.symm).symm
  · rintro rfl
    rw [real_inner_smul_self_left, inv_mul_cancel_left₀ hn]

section LinearStep
variable [CompleteSpace E] [CompleteSpace F]

/-- The Jacobian J is evaluated on the training batch. The evaluation
risk supplies a gradient g in *parameter* space. P is fixed across v. -/
def target (J : E →L[ℝ] F) (P : E →L[ℝ] E) (g : E) : F := J (adjoint P g)

theorem score (J : E →L[ℝ] F) (P : E →L[ℝ] E) (g : E) (v : F) (η : ℝ) :
    -inner ℝ g ((-η) • P (adjoint J v)) = η * inner ℝ v (target J P g) := by
  rw [real_inner_smul_right, ← adjoint_inner_left, adjoint_inner_right,
    real_inner_comm v, target]
  ring

/-- The target score is the derivative of the decrease in evaluation risk.
Here v comes from differentiating the actual training loss on features. -/
theorem risk_slope {H : E → F} {L : F → ℝ} {R : E → ℝ} {θ g : E} {v : F}
    {J : E →L[ℝ] F} (P : E →L[ℝ] E)
    (hH : HasFDerivAt H J θ) (hL : HasGradientAt L v (H θ)) (hR : HasGradientAt R g θ) :
    HasDerivAt (fun t : ℝ => R θ - R (θ - t • P (gradient (L ∘ H) θ)))
      (inner ℝ v (target J P g)) 0 := by
  rw [(Pullback.through_head hH hL).gradient]
  let u := P (adjoint J v)
  have hd : HasDerivAt (fun t : ℝ => θ - t • u) (-u) 0 :=
    by simpa only [one_smul] using ((hasDerivAt_id' (0 : ℝ)).smul_const u).const_sub θ
  have hr : HasGradientAt R g (θ - (0 : ℝ) • u) := by simpa
  have h := (hr.hasFDerivAt.comp_hasDerivAt 0 hd).const_sub (R θ)
  simpa only [Function.comp_def, InnerProductSpace.toDual_apply_apply, inner_neg_right,
    neg_neg, u, ← adjoint_inner_left P, adjoint_inner_right J, target,
    real_inner_comm v] using h

/-- Linear map from a free training feature gradient to the velocity of
a measurement whose parameter derivative is A. -/
def variation (A : E →L[ℝ] M) (J : E →L[ℝ] F) (P : E →L[ℝ] E) : F →L[ℝ] M :=
  -(A.comp (P.comp (adjoint J)))

theorem measurement_slope {f : E → M} {θ : E} {A : E →L[ℝ] M}
    (hf : HasFDerivAt f A θ) (J : E →L[ℝ] F) (P : E →L[ℝ] E) (v : F) :
    HasDerivAt (fun t : ℝ => f (θ - t • P (adjoint J v))) (variation A J P v) 0 := by
  let u := P (adjoint J v)
  have hd : HasDerivAt (fun t : ℝ => θ - t • u) (-u) 0 :=
    by simpa only [one_smul] using ((hasDerivAt_id' (0 : ℝ)).smul_const u).const_sub θ
  have ha : HasFDerivAt f A (θ - (0 : ℝ) • u) := by simpa
  simpa only [Function.comp_def, map_neg, variation, neg_apply, comp_apply, u]
    using ha.comp_hasDerivAt 0 hd

end LinearStep

/-- Best possible error over unrestricted v, for instance with T = variation A J P.
Further restrictions on attainable gradients can only raise this lower bound. -/
theorem attainable [FiniteDimensional ℝ M] (T : F →L[ℝ] M) (b : M) :
    let r := b - T.range.starProjection b
    (∀ v, inner ℝ r (T v) = 0) ∧
    IsLeast (Set.range fun v => ‖b - T v‖) ‖r‖ ∧
    ((∃ v, T v = b) ↔ r = 0) := by
  dsimp only
  refine ⟨fun v => Submodule.starProjection_inner_eq_zero _ _ ⟨v, rfl⟩, ⟨?_, ?_⟩, ?_⟩
  · obtain ⟨v, hv⟩ := T.range.starProjection_apply_mem b
    exact ⟨v, congrArg (fun z => ‖b - z‖) hv⟩
  · rintro _ ⟨v, rfl⟩
    rw [Submodule.starProjection_minimal]
    exact ciInf_le ⟨0, Set.forall_mem_range.mpr fun _ => norm_nonneg _⟩
      (⟨T v, v, rfl⟩ : T.range)
  · rw [sub_eq_zero, eq_comm (a := b), Submodule.starProjection_eq_self_iff]
    rfl

section Trajectories

/-- Scalar comparison with a quadratic barrier. -/
private theorem quadratic_upper {f f' : ℝ → ℝ} {C : ℝ}
    (hd : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt f (f' t) t)
    (hu : ∀ t ∈ Set.Icc (0 : ℝ) 1, f' t ≤ C * t) :
    f 1 - f 0 ≤ C / 2 := by
  have hp (t : ℝ) : HasDerivAt (fun a => a^2 * C / 2) (C * t) t := by
    convert (((hasDerivAt_id' t).pow 2).mul_const C).div_const 2 using 1
    norm_num
    ring
  have hb (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) := (hd t ht).fun_sub (hp t)
  obtain ⟨t, ht, he⟩ := exists_hasDerivAt_eq_slope (fun a => f a - a^2 * C / 2)
    (fun a => f' a - C * a) zero_lt_one
    (fun a ha => (hb a ha).continuousAt.continuousWithinAt)
    (fun a ha => hb a (Set.Ioo_subset_Icc_self ha))
  norm_num at he
  linarith [hu t (Set.Ioo_subset_Icc_self ht)]

variable [CompleteSpace E]

/-- Only smoothness on the segment from x to y is needed. The Lipschitz
bound can even be checked against the starting point alone. -/
structure SmoothStep (R : E → ℝ) (G : E → E) (x y : E) (L : ℝ) : Prop where
  nonneg : 0 ≤ L
  grad : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasGradientAt R (G (x + t • (y - x))) (x + t • (y - x))
  lip : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖G (x + t • (y - x)) - G x‖ ≤ L * ‖t • (y - x)‖

variable {R : E → ℝ} {G : E → E}

theorem finite_step {x y : E} {L : ℝ} (h : SmoothStep R G x y L) :
    |R x - R y - (-inner ℝ (G x) (y - x))| ≤ L * ‖y - x‖^2 / 2 := by
  let d := y - x
  let f := fun t : ℝ => R (x + t • d) - t * inner ℝ (G x) d
  let f' := fun t : ℝ => inner ℝ (G (x + t • d) - G x) d
  have hd (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : HasDerivAt f (f' t) t := by
    have hp : HasDerivAt (fun a : ℝ => x + a • d) d t := by
      simpa only [one_smul] using ((hasDerivAt_id' t).smul_const d).const_add x
    have hr := (h.grad t ht).hasFDerivAt.comp_hasDerivAt t hp
    simpa only [f, f', inner_sub_left, Function.comp_def, InnerProductSpace.toDual_apply_apply,
      one_mul] using hr.fun_sub ((hasDerivAt_id' t).mul_const (inner ℝ (G x) d))
  have hb (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : |f' t| ≤ L * ‖d‖^2 * t := by
    refine (abs_real_inner_le_norm _ _).trans ?_
    refine (mul_le_mul_of_nonneg_right (h.lip t ht) (norm_nonneg d)).trans ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]
    dsimp only [d]
    exact le_of_eq (by ring)
  have h₁ := quadratic_upper hd (fun t ht => le_of_abs_le (hb t ht))
  have h₂ := quadratic_upper (f := -f) (f' := -f') (fun t ht => (hd t ht).neg)
    (fun t ht => neg_le_abs _ |>.trans (hb t ht))
  have h₀ : f 0 = R x := by simp [f]
  have he : f 1 = R y - inner ℝ (G x) (y - x) := by simp [f, d]
  simp only [Pi.neg_apply, h₀, he, d] at h₁ h₂
  rw [abs_le]
  constructor <;> linarith

/-- Predicted risk reduction using the actual displacement on each step. -/
def predicted (G : E → E) (x : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ Finset.range n, -inner ℝ (G (x i)) (x (i + 1) - x i)

def remainderBound (L : ℕ → ℝ) (x : ℕ → E) (n : ℕ) : ℝ :=
  ∑ i ∈ Finset.range n, L i * ‖x (i + 1) - x i‖^2 / 2

variable {x y : ℕ → E} {L K : ℕ → ℝ} {n : ℕ}

theorem trajectory (h : ∀ i < n, SmoothStep R G (x i) (x (i + 1)) (L i)) :
    |R (x 0) - R (x n) - predicted G x n| ≤ remainderBound L x n := by
  rw [← Finset.sum_range_sub' (fun i => R (x i)) n, predicted, ← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i hi => finite_step (h i (Finset.mem_range.mp hi)))

theorem deterioration (h : ∀ i < n, SmoothStep R G (x i) (x (i + 1)) (L i))
    (hbad : predicted G x n < -remainderBound L x n) : R (x 0) < R (x n) := by
  linarith [le_of_abs_le (trajectory h)]

/-- Each run uses its own gradients, displacements and segment constants.
This also covers continuing two trajectories with different starting risks. -/
theorem advantage
    (hx : ∀ i < n, SmoothStep R G (x i) (x (i + 1)) (L i))
    (hy : ∀ i < n, SmoothStep R G (y i) (y (i + 1)) (K i)) :
    |(R (y n) - R (x n)) - (R (y 0) - R (x 0) + predicted G x n - predicted G y n)| ≤
      remainderBound L x n + remainderBound K y n := by
  have he : (R (y n) - R (x n)) - (R (y 0) - R (x 0) + predicted G x n - predicted G y n) =
      (R (x 0) - R (x n) - predicted G x n) - (R (y 0) - R (y n) - predicted G y n) := by ring
  rw [he]
  exact (abs_sub _ _).trans (add_le_add (trajectory hx) (trajectory hy))

theorem preserves_advantage
    (hx : ∀ i < n, SmoothStep R G (x i) (x (i + 1)) (L i))
    (hy : ∀ i < n, SmoothStep R G (y i) (y (i + 1)) (K i))
    (hgap : remainderBound L x n + remainderBound K y n <
      R (y 0) - R (x 0) + predicted G x n - predicted G y n) :
    R (x n) < R (y n) := by
  linarith [(abs_le.mp (advantage hx hy)).1]

end Trajectories
end StableSSL.Projectors.Desired
