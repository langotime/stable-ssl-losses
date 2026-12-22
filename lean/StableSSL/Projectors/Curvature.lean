module

public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Dimension.Free
public import Mathlib.Algebra.Order.Star.Real
public import Mathlib.Analysis.Matrix.PosDef
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Local metric, bottlenecks and directional Hessian of a composed loss. -/
open Matrix ContinuousLinearMap Filter
open scoped Topology

@[expose] public noncomputable section
namespace StableSSL.Projectors
variable {a b c : ℕ}

theorem bottleneck (A : Matrix (Fin b) (Fin a) ℝ) (B : Matrix (Fin c) (Fin b) ℝ) :
    ((B * A)ᵀ * (B * A)).rank ≤ min a (min b c) := by
  rw [rank_transpose_mul_self]
  exact le_min (B*A).rank_le_width
    (le_min ((rank_mul_le_left B A).trans B.rank_le_width) (B*A).rank_le_height)

/-- Count only coordinates with nonzero activation derivative. -/
theorem active_width (A : Matrix (Fin b) (Fin a) ℝ) (B : Matrix (Fin c) (Fin b) ℝ)
    (s : Fin b → ℝ) [DecidableEq ℝ] :
    (B * diagonal s * A).rank ≤ Fintype.card {i // s i ≠ 0} := by
  rw [← Matrix.rank_diagonal]
  exact (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)

theorem metric (J : Matrix (Fin b) (Fin a) ℝ) (v : Fin a → ℝ) :
    v ⬝ᵥ (Jᵀ * J) *ᵥ v = (J *ᵥ v) ⬝ᵥ (J *ᵥ v) := by
  rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]

theorem metric_spectrum (J : Matrix (Fin b) (Fin a) ℝ) :
    ∃ h : (Jᵀ * J).IsHermitian,
      (∀ i, 0 ≤ h.eigenvalues i) ∧ Fintype.card {i // h.eigenvalues i ≠ 0} = J.rank := by
  have hp : (Jᵀ * J).PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self J
  exact ⟨hp.isHermitian, hp.eigenvalues_nonneg,
    hp.isHermitian.rank_eq_card_non_zero_eigs.symm.trans (rank_transpose_mul_self J)⟩

variable {E F G : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F] [NormedAddCommGroup G] [InnerProductSpace ℝ G]

/-- Every linear map of rank at most the bottleneck width factors through it. -/
theorem factor_linear [FiniteDimensional ℝ E] [FiniteDimensional ℝ F]
    (L : E →ₗ[ℝ] G) (h : Module.finrank ℝ L.range ≤ Module.finrank ℝ F) :
    ∃ A : E →ₗ[ℝ] F, ∃ B : F →ₗ[ℝ] G, B.comp A = L := by
  obtain ⟨j, hj⟩ := finrank_le_iff_exists_linearMap.mp h
  obtain ⟨r, hr⟩ := j.exists_leftInverse_of_injective (LinearMap.ker_eq_bot.mpr hj)
  refine ⟨j.comp L.rangeRestrict, L.range.subtype.comp r, ?_⟩
  ext x
  exact congrArg (fun z : L.range => z.val) (LinearMap.congr_fun hr (L.rangeRestrict x))

theorem chain_gain {f : E → F} {g : F → G} {x : E}
    {A : E →L[ℝ] F} {B : F →L[ℝ] G} (hf : HasFDerivAt f A x) (hg : HasFDerivAt g B (f x))
    (U : Set E) {s t : ℝ} (ht : 0 ≤ t) (ha : ∀ u ∈ U, s * ‖u‖ ≤ ‖A u‖)
    (hb : ∀ v ∈ A '' U, t * ‖v‖ ≤ ‖B v‖) :
    HasFDerivAt (g ∘ f) (B.comp A) x ∧ ∀ u ∈ U,
      t * s * ‖u‖ ≤ ‖B (A u)‖ ∧ ‖B (A u)‖ ≤ ‖B‖ * ‖A‖ * ‖u‖ := by
  refine ⟨hg.comp x hf, fun u hu => ?_⟩
  rw [mul_assoc, mul_assoc]
  exact ⟨(mul_le_mul_of_nonneg_left (ha u hu) ht).trans (hb _ ⟨u, hu, rfl⟩),
    (B.le_opNorm _).trans (mul_le_mul_of_nonneg_left (A.le_opNorm u) (norm_nonneg _))⟩

/-- Along a line through the head input, h is the output path, v its
velocity and a its acceleration. H is the derivative of the loss differential. -/
theorem hessian {h v : ℝ → E} {a : E} {t : ℝ}
    {L : E → ℝ} {dL : E → E →L[ℝ] ℝ} {H : E →L[ℝ] E →L[ℝ] ℝ}
    (hh : ∀ᶠ s in 𝓝 t, HasDerivAt h (v s) s)
    (hv : HasDerivAt v a t)
    (hl : ∀ᶠ s in 𝓝 t, HasFDerivAt L (dL (h s)) (h s))
    (hd : HasFDerivAt dL H (h t)) :
    HasDerivAt (deriv (L ∘ h)) (H (v t) (v t) + dL (h t) a) t := by
  refine ((hd.comp_hasDerivAt t hh.self_of_nhds).clm_apply hv).congr_of_eventuallyEq ?_
  filter_upwards [hh, hl] with s hs ls
  exact (ls.comp_hasDerivAt s hs).deriv

/-- Two branches of the curvature test. The second applies when the
velocity vanishes, including directions killed by the head Jacobian. -/
theorem curvature_sign (H : E →L[ℝ] E →L[ℝ] ℝ) (r : E →L[ℝ] ℝ) (v a : E) :
    ((0 ≤ H v v ∧ (r = 0 ∨ a = 0)) → 0 ≤ H v v + r a) ∧
    ((H v v ≤ 0 ∧ r a < 0) → H v v + r a < 0) := by
  constructor
  · rintro ⟨h, h'|h'⟩ <;> simp [h', h]
  · rintro ⟨hn, h⟩
    exact add_neg_of_nonpos_of_neg hn h

/-- An open ball about the identity contains no negative direction.
The perturbation need not even be self-adjoint. -/
theorem positive_ball (T : E →L[ℝ] E) (h : ‖T - ContinuousLinearMap.id ℝ E‖ < 1)
    {v : E} (hv : v ≠ 0) : 0 < inner ℝ v (T v) := by
  have a := (T - ContinuousLinearMap.id ℝ E).le_opNorm v
  have b := a.trans_lt (mul_lt_of_lt_one_left (norm_pos_iff.mpr hv) h)
  have c := (abs_real_inner_le_norm v _).trans_lt
    (mul_lt_mul_of_pos_left b (norm_pos_iff.mpr hv))
  change |inner ℝ v (T v - v)| < _ at c
  rw [inner_sub_right,
    real_inner_self_eq_norm_sq] at c
  nlinarith [(abs_lt.mp c).1]

/-- Signed curvature for a smooth scalar head h(t)=k t²/2 and
squared loss to target -1. The residual at zero equals one for every a. -/
theorem quadratic_head (k : ℝ) :
    let h := fun t : ℝ => k * t ^ 2 / 2
    let L := fun z : ℝ => (z + 1)^2 / 2
    HasDerivAt L 1 (h 0) ∧ HasDerivAt (L ∘ h) 0 0 ∧
      HasDerivAt (deriv (L ∘ h)) k 0 := by
  intro h L
  have hl (z : ℝ) : HasDerivAt L (z + 1) z := by
    unfold L
    convert (((hasDerivAt_id' z).add_const 1).pow 2).div_const 2 using 1
    ring
  have hh (t : ℝ) : HasDerivAt h (k * t) t := by
    unfold h
    convert (((hasDerivAt_id' t).pow 2).const_mul k).div_const 2 using 1
    ring
  have hd (t : ℝ) : HasDerivAt (L ∘ h) ((h t + 1) * (k*t)) t :=
    (hl _).comp t (hh t)
  have e : deriv (L ∘ h) = fun t => (h t + 1) * (k*t) := funext fun t => (hd t).deriv
  have hz : h 0 = 0 := by simp [h]
  refine ⟨by simpa only [hz, zero_add] using hl (h 0), by simpa using hd 0, ?_⟩
  rw [e]
  simpa [hz] using ((hh 0).add_const 1).fun_mul ((hasDerivAt_id' (0:ℝ)).const_mul k)

/-- The negative direction persists under a strictly smaller error budget. -/
theorem negative_with_slack {pull interaction err margin : ℝ}
    (hp : pull ≤ margin) (hi : interaction < -(margin + |err|)) :
    pull + interaction + err < 0 := by linarith [le_abs_self err]

end StableSSL.Projectors
