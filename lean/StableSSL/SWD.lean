module

public import Mathlib.Algebra.Order.Rearrangement
public import StableSSL.Common
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! One equally weighted slice of the finite quantile grid used by SWD and VISReg. -/
open Finset

@[expose] public noncomputable section

namespace StableSSL.SWD

variable {B : ℕ} (x q : Fin B → ℝ)

def cost : ℝ := (∑ i, (x i - q i) ^ 2) / B

theorem cost_nonneg : 0 ≤ cost x q := by
  unfold cost
  positivity

theorem cost_zero_iff (hB : 0 < B) : cost x q = 0 ↔ x = q := by
  have hb : (B : ℝ) ≠ 0 := by positivity
  simp [cost, div_eq_zero_iff, hb, sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (x i - q i)),
    sub_eq_zero, funext_iff]

/-- Pairing in sorted order minimizes the cost even if several values coincide. -/
theorem sorted_optimal (hx : Monotone x) (hq : Monotone q) (σ : Equiv.Perm (Fin B)) :
    cost x q ≤ cost x (q ∘ σ) := by
  have expand (y : Fin B → ℝ) :
      (∑ i, (x i - y i) ^ 2) =
        (∑ i, x i ^ 2) - 2 * (∑ i, x i * y i) + ∑ i, y i ^ 2 := by
    simp only [sub_sq, mul_assoc, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  unfold cost
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg B)
  rw [expand, expand]
  simp only [Function.comp_apply, Equiv.sum_comp σ (fun i => q i ^ 2)]
  linarith [(hx.monovary hq).sum_mul_comp_perm_le_sum_mul (σ := σ)]

end StableSSL.SWD
