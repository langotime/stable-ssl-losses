module

public import Mathlib.Analysis.InnerProductSpace.GramMatrix
public import Mathlib.Analysis.Matrix.Normed
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Transfer on matched finite states. Use the Frobenius norm throughout. -/
open Matrix LinearMap
open scoped Matrix.Norms.Frobenius

@[expose] public noncomputable section
namespace StableSSL.Projectors

variable {ι d k : Type} [Fintype ι] [Fintype d] [Fintype k]
variable {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Center each representation independently, including after the head. -/
def centered (x : ι → E) (i : ι) : E :=
  x i - (Fintype.card ι : ℝ)⁻¹ • ∑ j, x j

theorem centered_sum [Nonempty ι] (x : ι → E) : ∑ i, centered x i = 0 := by
  have hc : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  simp [centered, Finset.sum_sub_distrib, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, hc]

theorem centered_linear (x : ι → E) (g : E →ₗ[ℝ] F) :
    centered (g ∘ x) = g ∘ centered x := by
  funext i
  simp [centered, map_sum]

/-- A row span presented by the coefficient map. -/
abbrev synth (x : ι → E) := (Fintype.linearCombination ℝ x).rangeRestrict

theorem row_span (x : ι → E) :
    (Fintype.linearCombination ℝ x).range = Submodule.span ℝ (Set.range x) :=
  Fintype.range_linearCombination ℝ x

theorem synth_inner (x : ι → E) (a b : ι → ℝ) :
    inner ℝ (synth x a) (synth x b) = star a ⬝ᵥ (gram ℝ x *ᵥ b) :=
  (star_dotProduct_gram_mulVec x a b).symm

/-- Exact agreement iff a linear isometry carries every corresponding
combination of rows to its counterpart, also with unequal feature widths. -/
theorem gram_iff_isometry (x : ι → E) (y : ι → F) :
    gram ℝ x = gram ℝ y ↔
    ∃ e : (Fintype.linearCombination ℝ x).range ≃ₗᵢ[ℝ] (Fintype.linearCombination ℝ y).range,
      ∀ a, e (synth x a) = synth y a := by
  classical
  constructor
  · intro h
    obtain ⟨r, hr⟩ := (synth x).exists_rightInverse_of_surjective
      (Fintype.linearCombination ℝ x).range_rangeRestrict
    have section_eq : ∀ z, synth x (r z) = z := fun z => LinearMap.congr_fun hr z
    have hi : ∀ a b, inner ℝ (synth y a) (synth y b) = inner ℝ (synth x a) (synth x b) := by
      intros
      rw [synth_inner, synth_inner, h]
    let f := (synth y).comp r
    have hf : ∀ a b, inner ℝ (f a) (f b) = inner ℝ a b := by
      intro a b
      rw [show f a = synth y (r a) from rfl, show f b = synth y (r b) from rfl, hi,
        section_eq, section_eq]
    let e := f.isometryOfInner hf
    have he (a : ι → ℝ) : e (synth x a) = synth y a := by
      change synth y (r (synth x a)) = synth y a
      rw [← sub_eq_zero, ← map_sub, ← inner_self_eq_zero (𝕜 := ℝ), hi, map_sub, section_eq,
        sub_self, inner_zero_right]
    have onto : Function.Surjective e := by
      intro z
      obtain ⟨a, rfl⟩ := (Fintype.linearCombination ℝ y).surjective_rangeRestrict z
      exact ⟨synth x a, he a⟩
    exact ⟨LinearIsometryEquiv.ofSurjective e onto, he⟩
  · rintro ⟨e, he⟩
    have hi (a b : ι → ℝ) := e.inner_map_map (synth x a) (synth x b)
    ext i j
    specialize hi (Pi.single i 1) (Pi.single j 1)
    rw [he, he, synth_inner, synth_inner] at hi
    simpa [dotProduct, mulVec, Pi.single_apply, gram_apply] using hi.symm

abbrev Square (ι : Type) := Matrix ι ι ℝ

/-- For input Grams A,B and output Grams U,V, compare the two signed distortions. -/
theorem transfer (A B U V : Square ι) :
    |‖A - B‖ - ‖(A - U) - (B - V)‖| ≤ ‖U - V‖ := by
  simpa only [show A - B - ((A - U) - (B - V)) = U - V by abel] using
    abs_norm_sub_norm_le (A - B) ((A - U) - (B - V))

omit [Fintype ι] in
theorem transfer_iff (A B U V : Square ι) (h : U = V) :
    A = B ↔ A - U = B - V := by rw [h, sub_left_inj]

omit [Fintype ι] in
/-- For Z = XW, WWᵀ is the projection on retained input directions. -/
theorem residual [DecidableEq d] (X : Matrix ι d ℝ) (W : Matrix d k ℝ)
    (hp : W * Wᵀ * (W * Wᵀ) = W * Wᵀ) :
    let R := X * (1 - W * Wᵀ)
    X * Xᵀ - (X * W) * (X * W)ᵀ = R * Rᵀ := by
  dsimp only
  have hi : (1 - W * Wᵀ) * (1 - W * Wᵀ) = 1 - W * Wᵀ := by
    rw [Matrix.sub_mul, Matrix.one_mul, Matrix.mul_sub, Matrix.mul_one, hp, sub_self, sub_zero]
  rw [Matrix.transpose_mul (X) (1 - _), Matrix.transpose_sub, transpose_one,
    Matrix.transpose_mul W, transpose_transpose, ← Matrix.mul_assoc, Matrix.mul_assoc X _ (1 - _),
    hi, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul, Matrix.transpose_mul]
  simp only [Matrix.mul_assoc]

/-- Uniform squared-distance stability without any full-rank assumption. -/
theorem distance_error (x : ι → E) (y : ι → F) (i j : ι) :
    |‖x i - x j‖ ^ 2 - ‖y i - y j‖ ^ 2| ≤ 2 * ‖gram ℝ x - gram ℝ y‖ := by
  classical
  by_cases h : i = j
  · subst i
    simp
  let M := gram ℝ x - gram ℝ y
  have pair (f : ι → ℝ) : f i ^ 2 + f j ^ 2 ≤ ∑ k, f k ^ 2 := by
    simpa [h] using Finset.sum_le_sum_of_subset_of_nonneg
      (f := fun k => f k ^ 2) (Finset.subset_univ ({i,j} : Finset ι))
      (fun k _ _ => sq_nonneg _)
  have sub : M i i ^ 2 + M i j ^ 2 + (M j i ^ 2 + M j j ^ 2) ≤ ‖M‖ ^ 2 := by
    refine (add_le_add (pair (M i)) (pair (M j))).trans ?_
    rw [Matrix.frobenius_norm_def, ← Real.sqrt_eq_rpow, Real.sq_sqrt (by positivity)]
    simpa [h, Real.norm_eq_abs] using Finset.sum_le_sum_of_subset_of_nonneg
      (f := fun p => ∑ q, M p q ^ 2) (Finset.subset_univ ({i,j} : Finset ι))
      (fun _ _ _ => by positivity)
  have key : ‖x i - x j‖ ^ 2 - ‖y i - y j‖ ^ 2 = M i i + M j j - M i j - M j i := by
    simp only [M, Matrix.sub_apply, gram_apply, norm_sub_sq_real, real_inner_self_eq_norm_sq,
      real_inner_comm (x j) (x i), real_inner_comm (y j) (y i)]
    ring
  rw [key]
  apply le_of_sq_le_sq _ (by positivity)
  rw [sq_abs]
  change _ ≤ (2 * ‖M‖) ^ 2
  nlinarith [sq_nonneg (M i i - M j j), sq_nonneg (M i j - M j i),
    sq_nonneg (M i i + M j j + M i j + M j i)]

theorem centered_distance (x : ι → E) (y : ι → F) (i j : ι) :
    |‖x i - x j‖ ^ 2 - ‖y i - y j‖ ^ 2| ≤
      2 * ‖gram ℝ (centered x) - gram ℝ (centered y)‖ := by
  simpa only [centered, sub_sub_sub_cancel_right] using distance_error (centered x) (centered y) i j

/-- Invertible heads can agree on nonconstant outputs yet differ in scale
on their centered inputs. Squaring can hide the same discrepancy entirely. -/
theorem failures :
    let x : Fin 2 → ℝ := ![-1, 1]
    let y : Fin 2 → ℝ := ![-2, 2]
    centered x = x ∧ centered y = y ∧
    gram ℝ x ≠ gram ℝ y ∧ (fun i => y i / 2) = x ∧
    centered (fun i => x i ^ 2) = centered (fun i => y i ^ 2) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · funext i
    norm_num [centered, Fin.sum_univ_two]
  · funext i
    norm_num [centered, Fin.sum_univ_two]
  · intro h
    have e := congrArg (fun M : Matrix (Fin 2) (Fin 2) ℝ => M 0 0) h
    norm_num [gram_apply, RCLike.inner_apply] at e
  · funext i
    fin_cases i <;> norm_num
  · funext i
    fin_cases i <;> norm_num [centered, Fin.sum_univ_two]

end StableSSL.Projectors
