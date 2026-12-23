module

public import StableSSL.Projectors.Curvature
public import StableSSL.Projectors.Normalization
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Adjoint
public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Interpolating prescribed gradient pairs at one snapshot of a head. -/
@[expose] public noncomputable section
namespace StableSSL.Projectors.Pullback

variable {E F H C : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup C] [InnerProductSpace ℝ C]

section Gradient
open ContinuousLinearMap
variable [CompleteSpace E] [CompleteSpace F]

theorem through_head {g : E → F} {x : E} {J : E →L[ℝ] F} {L : F → ℝ} {u : F}
    (hg : HasFDerivAt g J x) (hl : HasGradientAt L u (g x)) :
    HasGradientAt (L ∘ g) (adjoint J u) x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h := hl.hasFDerivAt.comp x hg
  convert h using 1
  ext v
  simp only [InnerProductSpace.toDual_apply_apply, comp_apply, adjoint_inner_left]

/-- This includes centering and whitening with fixed statistics. -/
theorem affine (W : E →L[ℝ] F) (b : F) {x : E} {L : F → ℝ} {u : F}
    (hl : HasGradientAt L u (W x + b)) :
    HasGradientAt (fun z => L (W z + b)) (adjoint W u) x :=
  through_head (W.hasFDerivAt.add_const b) hl

/-- Any shared pullback T is realized by the forward map T*. -/
theorem realize (T : F →L[ℝ] E) {x : E} {L : F → ℝ} {u : F}
    (hl : HasGradientAt L u (adjoint T x)) :
    HasGradientAt (L ∘ adjoint T) (T u) x := by
  simpa only [adjoint_adjoint] using through_head (adjoint T).hasFDerivAt hl

end Gradient

section Fit
open LinearMap
variable {M : Type} [AddCommGroup M] [Module ℝ M]

/-- U and V synthesize output probes and desired input responses from the
same coefficients. The extension can be chosen with range contained in V's. -/
private theorem extend_fit (U : M →ₗ[ℝ] F) (V : M →ₗ[ℝ] E) (h : ker U ≤ ker V) :
    ∃ T : F →ₗ[ℝ] E, T.comp U = V ∧ T.range ≤ V.range := by
  obtain ⟨s, hs⟩ := U.rangeRestrict.exists_rightInverse_of_surjective U.range_rangeRestrict
  obtain ⟨p, hp⟩ := U.range.subtype.exists_leftInverse_of_injective U.range.ker_subtype
  refine ⟨V.comp (s.comp p), ?_, range_comp_le_range _ _⟩
  ext c
  change V (s (p (U.range.subtype (U.rangeRestrict c)))) = V c
  rw [show p (U.range.subtype (U.rangeRestrict c)) = U.rangeRestrict c from
    LinearMap.congr_fun hp _, ← sub_eq_zero, ← map_sub]
  apply h
  rw [mem_ker, map_sub, sub_eq_zero]
  exact congrArg Subtype.val (LinearMap.congr_fun hs (U.rangeRestrict c))

theorem fit_iff (U : M →ₗ[ℝ] F) (V : M →ₗ[ℝ] E) :
    (∃ T : F →ₗ[ℝ] E, T.comp U = V) ↔ ker U ≤ ker V := by
  constructor
  · rintro ⟨T, rfl⟩
    exact U.ker_le_ker_comp T
  · intro h
    obtain ⟨T, ht, _⟩ := extend_fit U V h
    exact ⟨T, ht⟩

/-- A freely chosen linear stack with a single bottleneck H. -/
theorem width_iff [FiniteDimensional ℝ C] [FiniteDimensional ℝ F] [FiniteDimensional ℝ H]
    (U : C →ₗ[ℝ] F) (V : C →ₗ[ℝ] E) :
    (∃ A : F →ₗ[ℝ] H, ∃ B : H →ₗ[ℝ] E, (B.comp A).comp U = V) ↔
    ker U ≤ ker V ∧ Module.finrank ℝ V.range ≤ Module.finrank ℝ H := by
  constructor
  · rintro ⟨A, B, rfl⟩
    exact ⟨U.ker_le_ker_comp _, (Submodule.finrank_mono
      (range_comp_le_range (A.comp U) B)).trans B.finrank_range_le⟩
  · rintro ⟨h, hw⟩
    obtain ⟨T, ht, hr⟩ := extend_fit U V h
    have hfin : FiniteDimensional ℝ V.range := by
      exact Module.Finite.of_surjective V.rangeRestrict V.surjective_rangeRestrict
    obtain ⟨A, B, he⟩ := factor_linear (F := H) T ((Submodule.finrank_mono hr).trans hw)
    exact ⟨A, B, by rw [he, ht]⟩

/-- Worst error over unit coefficient combinations, with arbitrary shared
linear pullbacks. The lower bound is attained with residual V Q. -/
theorem min_error [FiniteDimensional ℝ C] [FiniteDimensional ℝ F]
    (U : C →L[ℝ] F) (V : C →L[ℝ] E) :
    IsLeast (Set.range fun T : F →L[ℝ] E => ‖V - T.comp U‖)
      ‖V.comp U.ker.starProjection‖ := by
  let Q := U.ker.starProjection
  constructor
  · have hk : ker U.toLinearMap ≤ ker (V - V.comp Q).toLinearMap := by
      intro c hc
      change V c - V (Q c) = 0
      rw [show Q c = c from Submodule.starProjection_eq_self_iff.mpr hc, sub_self]
    obtain ⟨T, ht⟩ := (fit_iff _ _).mpr hk
    have he : T.toContinuousLinearMap.comp U = V - V.comp Q := by
      ext c
      exact LinearMap.congr_fun ht c
    exact ⟨T.toContinuousLinearMap, by dsimp only; rw [he, sub_sub_cancel]⟩
  · rintro _ ⟨T, rfl⟩
    apply ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _)
    intro c
    have hz : U (Q c) = 0 := (U.ker.orthogonalProjectionOnto c).property
    have h := (V - T.comp U).le_opNorm (Q c)
    change ‖V (Q c) - T (U (Q c))‖ ≤ _ at h
    rw [hz, map_zero, sub_zero] at h
    exact h.trans (mul_le_mul_of_nonneg_left (U.ker.norm_starProjection_apply_le c)
      (norm_nonneg _))

end Fit

/-- Near dependence can force a large gain even for an exact fit. -/
theorem gain_bound (T : F →L[ℝ] E) (u w : F) (v z : E) :
    ‖v - z‖ ≤ ‖v - T u‖ + ‖T‖ * ‖u - w‖ + ‖z - T w‖ := by
  have h := dist_triangle v (T u) z
  have h' := dist_triangle (T u) (T w) z
  simp only [dist_eq_norm] at h h'
  rw [← map_sub, norm_sub_rev (T w) z] at h'
  rw [add_assoc]
  exact h.trans (add_le_add le_rfl (h'.trans (add_le_add (T.le_opNorm _) le_rfl)))

/-- A shared first affine layer without a bypass. The downstream derivative
B can differ arbitrarily across examples. -/
theorem first_width [CompleteSpace E] [CompleteSpace F] [FiniteDimensional ℝ H]
    {ι : Type} (A : E →L[ℝ] H) (B : ι → H →L[ℝ] F) (u : ι → F) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range fun i =>
      ContinuousLinearMap.adjoint ((B i).comp A) (u i))) ≤ Module.finrank ℝ H := by
  refine le_trans (Submodule.finrank_mono ?_) (ContinuousLinearMap.adjoint A).toLinearMap.finrank_range_le
  apply Submodule.span_le.mpr
  rintro _ ⟨i, rfl⟩
  dsimp only
  rw [ContinuousLinearMap.adjoint_comp]
  exact ⟨ContinuousLinearMap.adjoint (B i) (u i), rfl⟩

section LayerNorm
open Matrix Real
variable {n : ℕ}

/-- Directional derivative of a single output coordinate of LayerNorm.
The output probe is the same coordinate vector at every input. -/
def lnSlope (γ β ε : ℝ) (i : Fin n) (z v : Fin n → ℝ) : ℝ :=
  deriv (fun t : ℝ => γ * scaleBlock (1 / n) ε
    (removeMean (fun j => z j + t * v j)) i + β) 0

theorem ln_slope (γ β ε : ℝ) (i : Fin n) (z v : Fin n → ℝ)
    (hz : removeMean z = z) (hv : removeMean v = v)
    (hp : 0 < 1 / n * (z ⬝ᵥ z) + ε) :
    lnSlope γ β ε i z v = γ * blockJ (1 / n) ε z v i := by
  let p := fun (t : ℝ) (j : Fin n) => z j + t * v j
  have dh : ∀ j, HasDerivAt (fun t => p t j) (v j) 0 := by
    intro j
    simpa [p] using (((hasDerivAt_id' (0:ℝ)).mul_const (v j)).const_add (z j))
  have h0 : p 0 = z := by ext; simp [p]
  have e := centered_slope (1 / n) γ β ε dh (by rwa [h0, hz]) i
  rw [h0, hz, hv] at e
  exact e.deriv

/-- Equal scale at both inputs, same perturbation, different response.
Only the radial correction survives subtraction. -/
theorem ln_gap (γ β ε : ℝ) (i : Fin n) (x y : Fin n → ℝ)
    (hx : removeMean x = x) (hy : removeMean y = y)
    (he : y ⬝ᵥ y = x ⬝ᵥ x) (ho : y ⬝ᵥ x = 0)
    (hp : 0 < 1 / n * (x ⬝ᵥ x) + ε) :
    lnSlope γ β ε i y x - lnSlope γ β ε i x x =
      γ * (x i * (1 / n * (x ⬝ᵥ x)) / (√(1 / n * (x ⬝ᵥ x) + ε))^3) := by
  rw [ln_slope _ _ _ _ y x hy hx (by rwa [he]), ln_slope _ _ _ _ x x hx hx hp,
    tangent _ _ _ _ ho, he]
  simp only [blockJ]
  ring

theorem ln_witness (β ε : ℝ) (hε : 0 < ε) :
    let x : Fin 4 → ℝ := ![1, -1, 1, -1]
    let y : Fin 4 → ℝ := ![1, 1, -1, -1]
    lnSlope 1 β ε 0 x x < lnSlope 1 β ε 0 y x := by
  intro x y
  have hx : removeMean x = x := by
    funext i
    norm_num [removeMean, x, Fin.sum_univ_succ]
  have hy : removeMean y = y := by
    funext i
    norm_num [removeMean, y, Fin.sum_univ_succ]
  have hxx : x ⬝ᵥ x = 4 := by norm_num [x, dotProduct, Fin.sum_univ_succ]
  rw [← sub_pos, ln_gap _ _ _ _ x y hx hy (by norm_num [x,y,dotProduct, Fin.sum_univ_succ])
    (by norm_num [x,y,dotProduct, Fin.sum_univ_succ]) (by rw [hxx]; positivity), hxx]
  norm_num [x]
  positivity

end LayerNorm
end StableSSL.Projectors.Pullback
