module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Basic.Real.Basic

/-! A tied group receives only the slots left after all strictly better scores. -/
public section
namespace StableSSL.TieCredit

/-- Uniform inclusion marginals and the available slot count uniquely determine
the target's expected credit. Natural subtraction saturates at zero. -/
theorem boundary {α : Type*} (ties : Finset α) (k better : ℕ)
    (nonempty : ties.Nonempty) (p : ℝ)
    (slots : ∑ _i ∈ ties, p = (min ties.card (k - better) : ℕ)) :
    p = (min ties.card (k - better) : ℕ) / (ties.card : ℝ) := by
  rw [Finset.sum_const, nsmul_eq_mul, mul_comm] at slots
  exact (eq_div_iff (Nat.cast_ne_zero.mpr (Finset.card_ne_zero.mpr nonempty))).2 slots

end StableSSL.TieCredit
