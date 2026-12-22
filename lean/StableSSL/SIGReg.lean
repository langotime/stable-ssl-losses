module

public import StableSSL.Common
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! One fixed projection. The grid weights multiply these integrands by the step
and the endpoint factors. Only the ordinary SIGReg statistic has a batch multiplier. -/
open Finset Real

@[expose] public noncomputable section

namespace StableSSL.SIGReg

variable {B : ℕ} (x : Fin B → ℝ) (t : ℝ)

def re := (∑ i, cos (t * x i)) / B
def im := (∑ i, sin (t * x i)) / B
def phi := exp (-(t ^ 2) / 2)

def plugin := B * ((re x t - phi t) ^ 2 + im x t ^ 2) * phi t

def u2 := (B * (re x t ^ 2 + im x t ^ 2) - 1) / (B - 1 : ℝ)

def raw := (u2 x t - 2 * re x t * phi t + phi t ^ 2) * phi t

/-- A finite equally spaced grid cannot identify the projected law. -/
theorem grid_shift {h : ℝ} (hh : 0 < h) (k : ℕ) :
    let y := fun i => x i + 2 * π / h
    raw y (k * h) = raw x (k * h) ∧ plugin y (k * h) = plugin x (k * h) := by
  intro y
  have phase (i) : k * h * y i = k * h * x i + k * (2 * π) := by
    unfold y
    field_simp
  simp only [raw, u2, plugin, re, im, phase, cos_add_nat_mul_two_pi, sin_add_nat_mul_two_pi,
    and_self]

theorem plugin_nonneg : 0 ≤ plugin x t := by
  unfold plugin phi
  positivity

theorem plugin_even : plugin x (-t) = plugin x t := by
  simp [plugin, re, im, phi, neg_mul, sum_neg_distrib, neg_div]

theorem raw_even : raw x (-t) = raw x t := by
  simp [raw, u2, re, im, phi, neg_mul, sum_neg_distrib, neg_div]

/-- The O(B) characteristic-function formula removes exactly the B self-pairs. -/
theorem u2_pairs (hB : 2 ≤ B) :
    u2 x t = (∑ i, ∑ j ∈ univ.erase i, cos (t * x i - t * x j)) / (B * (B - 1 : ℝ)) := by
  have hb : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  rw [sum_excluding_self univ (fun i j => cos (t * x i - t * x j))]
  simp only [sub_self, cos_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  simp_rw [cos_sub, sum_add_distrib, ← mul_sum, ← sum_mul]
  unfold u2 re im
  field_simp

/-- Finite-law unbiasedness under the two moment factorizations implied by iid
sampling. Only these identities are needed, so the weights can be arbitrary. -/
theorem u2_mean {Ω : Type} [Fintype Ω] (w : Ω → ℝ) (X : Ω → Fin B → ℝ)
    (hB : 2 ≤ B) (c s : ℝ)
    (hc : ∀ i j, i ≠ j →
      ∑ ω, w ω * (cos (t * X ω i) * cos (t * X ω j)) = c ^ 2)
    (hs : ∀ i j, i ≠ j →
      ∑ ω, w ω * (sin (t * X ω i) * sin (t * X ω j)) = s ^ 2) :
    ∑ ω, w ω * u2 (X ω) t = c ^ 2 + s ^ 2 := by
  have hb : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  simp_rw [u2_pairs _ _ hB, ← mul_div_assoc, div_eq_mul_inv, ← sum_mul, mul_sum]
  rw [sum_comm]
  have pair (i : Fin B) :
      (∑ ω, ∑ j ∈ univ.erase i, w ω * cos (t * X ω i - t * X ω j)) =
        ((B : ℝ) - 1) * (c ^ 2 + s ^ 2) := by
    rw [sum_comm]
    calc
      _ = ∑ _j ∈ univ.erase i, (c ^ 2 + s ^ 2) := by
        refine sum_congr rfl fun j hj => ?_
        have h := (mem_erase.mp hj).1.symm
        simp_rw [cos_sub, mul_add, sum_add_distrib, hc i j h, hs i j h]
      _ = _ := by simp [card_erase_of_mem, mul_add, Nat.cast_sub (show 1 ≤ B by omega)]
  simp_rw [pair, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Two opposite phases give a negative raw contribution at frequency one. -/
theorem raw_negative : raw ![0, π] 1 < 0 := by
  have hp : phi 1 < 1 := exp_lt_one_iff.mpr (by norm_num)
  have hn : 0 < phi 1 := exp_pos _
  apply mul_neg_of_neg_of_pos _ hn
  simp [u2, re, im, Fin.sum_univ_two]
  nlinarith

/-- Trapezoid formulas for n ≥ 1 intervals per side (n+1 nonnegative knots).
The full grid is indexed by distance from the central knot. -/
def full (f : ℝ → ℝ) (h : ℝ) (n : ℕ) : ℝ :=
  h * ((f (-(n * h)) + f (n * h)) / 2 + f 0 +
    ∑ k ∈ Ico 1 n, (f (-(k * h)) + f (k * h)))

def half (f : ℝ → ℝ) (h : ℝ) (n : ℕ) : ℝ :=
  h * ((f 0 + f (n * h)) / 2 + ∑ k ∈ Ico 1 n, f (k * h))

theorem fold_trapezoid {f : ℝ → ℝ} (even : ∀ t, f (-t) = f t) (h : ℝ) (n : ℕ) :
    full f h n = 2 * half f h n := by
  simp only [full, half, even, sum_add_distrib]
  ring

/-- Reweighting after doubling the regularizer preserves the relative weights,
but scales the full training objective. -/
theorem weight_conversion (a r l : ℝ) (hl : l ≤ 1) :
    (1 - l / (2 - l)) * a + l / (2 - l) * (2 * r) =
      2 / (2 - l) * ((1 - l) * a + l * r) := by
  have h : 0 < 2 - l := by linarith
  field_simp
  ring

end StableSSL.SIGReg
