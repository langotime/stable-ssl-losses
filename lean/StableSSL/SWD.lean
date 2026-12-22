module

public import Mathlib.Algebra.Order.Rearrangement
public import StableSSL.Common
public import Mathlib.Data.Fin.Tuple.Sort
public import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! One equally weighted slice of the finite quantile grid used by SWD and VISReg. -/
open Finset Matrix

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

variable {D M : ℕ}

/-- Finite mean over the actual directions, with a shared sorted target grid. -/
def sliced (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ) (q : Fin B → ℝ) : ℝ :=
  (∑ m, let y := X *ᵥ W m
        cost (y ∘ Tuple.sort y) q) / M

theorem sliced_optimal (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (hq : Monotone q) (σ : Fin M → Equiv.Perm (Fin B)) :
    sliced X W q ≤ (∑ m, cost (X *ᵥ W m) (q ∘ σ m)) / M := by
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg M)
  refine sum_le_sum fun m _ => ?_
  let y := X *ᵥ W m
  let τ := Tuple.sort y
  refine (sorted_optimal _ _ (Tuple.monotone_sort y) hq (τ.trans (σ m))).trans_eq ?_
  unfold cost
  exact congrArg (fun a : ℝ => a / B) (Equiv.sum_comp τ (fun i => (y i - q (σ m i)) ^ 2))

theorem sliced_zero (W : Fin M → Fin D → ℝ) (hm : 0 < M) :
    sliced (0 : Matrix (Fin B) (Fin D) ℝ) W q = (∑ i, q i ^ 2) / B := by
  simp [sliced, cost, show (M : ℝ) ≠ 0 by positivity]

/-- A common positive rescaling keeps the order of a sorted projection.
This is its slope with the standardization denominator held fixed. -/
theorem frozen_slope :
    HasDerivAt (fun a : ℝ => cost (fun i => a * x i) q)
      ((∑ i, 2 * (x i - q i) * x i) / B) 1 := by
  have h (i : Fin B) : HasDerivAt (fun a : ℝ => (a * x i - q i) ^ 2)
      (2 * (x i - q i) * x i) 1 := by
    simpa using ((((hasDerivAt_id' (1 : ℝ)).mul_const (x i)).sub_const (q i)).fun_pow 2)
  exact (HasDerivAt.fun_sum fun i _ => h i).div_const _

/-- Sorting commutes with positive scaling, even in the presence of ties. -/
theorem sliced_slope (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ) :
    let y (m : Fin M) := (X *ᵥ W m) ∘ Tuple.sort (X *ᵥ W m)
    HasDerivAt (fun a : ℝ => sliced (a • X) W q)
      ((∑ m, (∑ i, 2 * (y m i - q i) * y m i) / B) / M) 1 := by
  intro y
  refine ((HasDerivAt.fun_sum fun m _ => frozen_slope (y m) q).div_const (M : ℝ)
    ).congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds (zero_lt_one : (0 : ℝ) < 1)] with a ha
  unfold sliced
  congr 1
  refine sum_congr rfl fun m _ => ?_
  dsimp only
  rw [smul_mulVec]
  have h : Monotone ((a • (X *ᵥ W m)) ∘ Tuple.sort (X *ᵥ W m)) :=
    fun _ _ hij => mul_le_mul_of_nonneg_left (Tuple.monotone_sort (X *ᵥ W m) hij) ha.le
  rw [Tuple.unique_monotone (Tuple.monotone_sort _) h]
  rfl

end StableSSL.SWD
