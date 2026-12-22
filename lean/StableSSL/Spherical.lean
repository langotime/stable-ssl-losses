module

public import StableSSL.Common
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! CC-PR for one view, matching _unbiased_m2_per_view in losses/spherical.py. -/
open Finset Matrix

@[expose] public section

namespace StableSSL

variable {B D : ℕ}

namespace CCPR

/-- The two branches agree even for zero rows or rows shorter than one. -/
theorem offdiag_eq (U : Matrix (Fin B) (Fin D) ℝ) :
    (∑ i, ∑ j ∈ univ.erase i, (U i ⬝ᵥ U j) ^ 2) =
      frobSq (Uᵀ * U) - ∑ i, (U i ⬝ᵥ U i) ^ 2 := by
  rw [sum_excluding_self univ (fun i j => (U i ⬝ᵥ U j) ^ 2), ← gram_frobSq]
  rfl

noncomputable def m2 (U : Matrix (Fin B) (Fin D) ℝ) : ℝ :=
  (∑ i, ∑ j ∈ univ.erase i, (U i ⬝ᵥ U j) ^ 2) / (B * ((B : ℝ) - 1))

/-- The nonnegative clamp in the feature-space branch is redundant over the reals. -/
theorem m2_bounds (U : Matrix (Fin B) (Fin D) ℝ) (hB : 2 ≤ B)
    (hU : ∀ i, U i ⬝ᵥ U i ≤ 1) : 0 ≤ m2 U ∧ m2 U ≤ 1 := by
  have hb : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  unfold m2
  constructor
  · exact div_nonneg (sum_nonneg fun i _ => sum_nonneg fun j _ => sq_nonneg _) (by positivity)
  · apply (div_le_one (by positivity)).mpr
    calc
      _ ≤ ∑ i : Fin B, ∑ _j ∈ univ.erase i, (1 : ℝ) :=
        sum_le_sum fun i _ => sum_le_sum fun j _ => dot_sq_le_one (hU i) (hU j)
      _ = _ := by simp [card_erase_of_mem, Nat.cast_sub (show 1 ≤ B by omega), mul_sub]

/-- The exact_b1 floor restores the diagonal for unit rows.
The second moment UᵀU/B is uncentered. -/
theorem exact_batch_pr (U : Matrix (Fin B) (Fin D) ℝ) (hB : 2 ≤ B)
    (unit : ∀ i, U i ⬝ᵥ U i = 1) :
    m2 U + 1 / ((B : ℝ) - 1) =
      (B : ℝ) / (B - 1) * frobSq ((B : ℝ)⁻¹ • (Uᵀ * U)) := by
  have hb : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  rw [m2, offdiag_eq, frobSq_smul]
  simp only [unit, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  field_simp
  ring

/-- The participation ratio uses the uncentered trace, which equals one here. -/
theorem participation_ratio (U : Matrix (Fin B) (Fin D) ℝ) (hB : 2 ≤ B)
    (unit : ∀ i, U i ⬝ᵥ U i = 1) :
    let C := (B : ℝ)⁻¹ • (Uᵀ * U)
    let pr := trace C ^ 2 / frobSq C
    0 < pr ∧ m2 U + 1 / ((B : ℝ) - 1) = (B : ℝ) / (B - 1) / pr := by
  intro C pr
  have hb : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  have ht : trace C = 1 := by
    unfold C
    rw [trace_smul, trace_mul_comm, smul_eq_mul]
    have hd (i) : (U * Uᵀ) i i = 1 := unit i
    simp [trace, hd, show (B : ℝ) ≠ 0 by positivity]
  have hm := (m2_bounds U hB fun i => (unit i).le).1
  have he := exact_batch_pr U hB unit
  have hf : 0 < frobSq C := by
    apply pos_of_mul_pos_right (a := (B : ℝ) / (B - 1)) _ (by positivity)
    unfold C
    rw [← he]
    positivity
  unfold pr
  rw [ht, one_pow, one_div, div_inv_eq_mul, he]
  exact ⟨by positivity, rfl⟩

/-- At zero the configured floor is positive but the full second moment vanishes. -/
theorem zero_rows (B D : ℕ) (hB : 2 ≤ B) :
    let U : Matrix (Fin B) (Fin D) ℝ := 0
    m2 U + 1 / ((B : ℝ) - 1) >
      (B : ℝ) / (B - 1) * frobSq ((B : ℝ)⁻¹ • (Uᵀ * U)) := by
  simp [m2, frobSq, dotProduct]
  exact hB

end CCPR
end StableSSL
