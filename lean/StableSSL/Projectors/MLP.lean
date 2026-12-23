module

public import StableSSL.Projectors.Pullback
public import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Width for a prescribed family of scalar-output gradients. -/
@[expose] public noncomputable section
namespace StableSSL.Projectors.Pullback
open ContinuousLinearMap Finset
open scoped Topology

variable {k : ℕ} {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
local notation "X" => EuclideanSpace ℝ (Fin k)

/-- First affine layer I with zero bias, elementwise activation, sum readout. -/
def mlp (φ : ℝ → ℝ) (x : X) : ℝ := ∑ j, φ (x j)

def pattern (a b : ℝ) (i : Fin k) : X :=
  WithLp.toLp 2 (fun j => if j = i then a else b)

theorem mlp_gradient {φ : ℝ → ℝ} {a b α β : ℝ} (ha : HasDerivAt φ α a)
    (hb : HasDerivAt φ β b) (i : Fin k) :
    HasGradientAt (mlp φ) (pattern α β i) (pattern a b i) := by
  let P : Fin k → X →L[ℝ] ℝ := EuclideanSpace.proj
  have d (j : Fin k) : HasDerivAt φ (pattern α β i j) (P j (pattern a b i)) := by
    change HasDerivAt φ (if j = i then α else β) (if j = i then a else b)
    split <;> assumption
  have h := HasFDerivAt.fun_sum (u := univ) fun j _ =>
    (d j).comp_hasFDerivAt _ (P j).hasFDerivAt
  rw [hasGradientAt_iff_hasFDerivAt]
  convert h using 1
  · rfl
  ext v
  rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
  simp [P, mul_comm]

/-- The coefficients of a dependence obey (α-β)c_j + β sum(c) = 0. -/
theorem independent {α β : ℝ} (hd : α ≠ β) (hs : α + ((k : ℝ) - 1) * β ≠ 0) :
    LinearIndependent ℝ (pattern (k := k) α β) := by
  rw [Fintype.linearIndependent_iff]
  intro c hc
  have eq (j : Fin k) : (α - β) * c j + β * ∑ i, c i = 0 := by
    have h := congrArg (EuclideanSpace.projₗ (𝕜 := ℝ) j) hc
    rw [map_sum, map_zero] at h
    have term (i : Fin k) : EuclideanSpace.projₗ j (c i • pattern α β i) =
        (if j = i then (α - β) * c i else 0) + β * c i := by
      change c i * (if j = i then α else β) = _
      split <;> ring
    simp only [term, sum_add_distrib, sum_ite_eq, mem_univ, ite_true, ← mul_sum] at h
    exact h
  have hz : ∑ i, c i = 0 := by
    apply (mul_eq_zero.mp (show (α + ((k : ℝ) - 1) * β) * (∑ i, c i) = 0 from ?_)).resolve_left hs
    have h := sum_eq_zero (s := univ) (fun j _ => eq j)
    rw [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    convert h using 1
    ring
  intro j
  have h := eq j
  rw [hz, mul_zero, add_zero] at h
  exact (mul_eq_zero.mp h).resolve_left (sub_ne_zero.mpr hd)

/-- Matching these scalar gradients through a common first affine layer
requires at least k hidden units, even with an arbitrary downstream Jacobian. -/
theorem mlp_width [FiniteDimensional ℝ H] {α β : ℝ}
    (hd : α ≠ β) (hs : α + ((k : ℝ) - 1) * β ≠ 0)
    (A : X →L[ℝ] H) (B : Fin k → H →L[ℝ] ℝ)
    (h : ∀ i, adjoint ((B i).comp A) 1 = pattern α β i) :
    k ≤ Module.finrank ℝ H := by
  have hw := first_width A B (fun _ => 1)
  rw [show (fun i => adjoint ((B i).comp A) (1:ℝ)) = pattern α β from funext h,
    finrank_span_eq_card (independent hd hs), Fintype.card_fin] at hw
  exact hw

theorem no_constant {α β : ℝ} (hd : α ≠ β) {i j : Fin k} (hij : i ≠ j) :
    pattern α β i ≠ pattern α β j := by
  intro h
  have e := congrArg (fun v : X => v i) h
  simp [pattern, hij, hd] at e

theorem relu_gradient (i : Fin k) :
    HasGradientAt (mlp (fun t => max t 0)) (pattern 1 0 i) (pattern 1 (-1) i) := by
  apply mlp_gradient
  · apply (hasDerivAt_id' (1:ℝ)).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds (by norm_num : (0:ℝ) < 1)] with t ht
    exact max_eq_left (le_of_lt ht)
  · apply (hasDerivAt_const (-1:ℝ) (0:ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds (by norm_num : (-1:ℝ) < 0)] with t ht
    exact max_eq_right (le_of_lt ht)

/-- Given the hidden Jacobians J, one readout must solve all derivative
constraints D simultaneously. The perturbations can vary independently. -/
theorem readout_iff {E F ι : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [Fintype ι]
    (J : ι → E →ₗ[ℝ] H) (D : ι → E →ₗ[ℝ] F) :
    (∃ W : H →ₗ[ℝ] F, ∀ i, W.comp (J i) = D i) ↔
    ∀ v : ι → E, (∑ i, J i (v i)) = 0 → (∑ i, D i (v i)) = 0 := by
  constructor
  · rintro ⟨W, hw⟩ v hv
    simp_rw [← hw, LinearMap.comp_apply, ← map_sum, hv, map_zero]
  · intro h
    classical
    let U := LinearMap.lsum ℝ (fun _ : ι => E) ℝ J
    let V := LinearMap.lsum ℝ (fun _ : ι => E) ℝ D
    have hk : U.ker ≤ V.ker := by
      intro v hv
      simp [U, V, LinearMap.sum_apply] at hv ⊢
      exact h v hv
    obtain ⟨W, hw⟩ := (fit_iff U V).mpr hk
    refine ⟨W, fun i => ?_⟩
    ext x
    have e := LinearMap.congr_fun hw (Pi.single i x)
    simp only [U, V, LinearMap.comp_apply, LinearMap.lsum_piSingle] at e
    exact e

end StableSSL.Projectors.Pullback
