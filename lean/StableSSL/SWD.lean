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

/-- For nonnegative scaling, sorting stays fixed, so the sliced cost is an exact
quadratic polynomial in the scale factor. -/
theorem sliced_quad (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (hm : 0 < M) {a : ℝ} (ha : 0 ≤ a) :
    let y (m : Fin M) := (X *ᵥ W m) ∘ Tuple.sort (X *ᵥ W m)
    sliced (a • X) W q =
      (∑ i, q i ^ 2) / B
        - 2 * a * ((∑ m, (∑ i, q i * y m i) / B) / M)
        + a ^ 2 * ((∑ m, (∑ i, y m i ^ 2) / B) / M) := by
  intro y
  have hM : (M : ℝ) ≠ 0 := by positivity
  have hslice (m : Fin M) :
      cost (((a • X) *ᵥ W m) ∘ Tuple.sort ((a • X) *ᵥ W m)) q =
        (∑ i, q i ^ 2) / B
          - 2 * a * ((∑ i, q i * y m i) / B)
          + a ^ 2 * ((∑ i, y m i ^ 2) / B) := by
    rw [smul_mulVec]
    have hmono : Monotone ((a • (X *ᵥ W m)) ∘ Tuple.sort (X *ᵥ W m)) :=
      fun _ _ hij => mul_le_mul_of_nonneg_left (Tuple.monotone_sort (X *ᵥ W m) hij) ha
    rw [Tuple.unique_monotone (Tuple.monotone_sort _) hmono]
    unfold cost
    have hexp :
        (∑ i, (a * y m i - q i) ^ 2) =
          (∑ i, q i ^ 2) - 2 * a * (∑ i, q i * y m i) + a ^ 2 * (∑ i, y m i ^ 2) := by
      have hterm (i : Fin B) :
          (a * y m i - q i) ^ 2 = q i ^ 2 - 2 * a * (q i * y m i) + a ^ 2 * y m i ^ 2 := by
        ring
      simp_rw [hterm, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    change (∑ i, (a * y m i - q i) ^ 2) / B = _
    rw [hexp]
    ring
  unfold sliced
  simp_rw [hslice, sum_add_distrib, sum_sub_distrib, ← mul_sum,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hM]

/-- Right-hand derivative of the sliced cost at zero along a nonnegative scaling ray. -/
theorem right_slope_zero (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ) (hm : 0 < M) :
    let y (m : Fin M) := (X *ᵥ W m) ∘ Tuple.sort (X *ᵥ W m)
    HasDerivWithinAt (fun a : ℝ => sliced (a • X) W q)
      (-2 * ((∑ m, (∑ i, q i * y m i) / B) / M)) (Set.Ici 0) 0 := by
  intro y
  set c0 := (∑ i, q i ^ 2) / B
  set c1 := (∑ m, (∑ i, q i * y m i) / B) / M
  set c2 := (∑ m, (∑ i, y m i ^ 2) / B) / M
  have hpoly : HasDerivAt (fun a : ℝ => c0 - 2 * a * c1 + a ^ 2 * c2) (-2 * c1) 0 := by
    have h1 : HasDerivAt (fun a : ℝ => 2 * a * c1) (2 * c1) 0 := by
      simpa using (((hasDerivAt_id' (0 : ℝ)).const_mul 2).mul_const c1)
    have h2 : HasDerivAt (fun a : ℝ => a ^ 2 * c2) 0 0 := by
      simpa using (((hasDerivAt_id' (0 : ℝ)).fun_pow 2).mul_const c2)
    simpa using ((hasDerivAt_const (0 : ℝ) c0).fun_sub h1).fun_add h2
  refine hpoly.hasDerivWithinAt.congr (fun a ha => ?_) ?_
  · exact sliced_quad q X W hm ha
  · exact sliced_quad q X W hm le_rfl

private theorem corr_double_sum (x q : Fin B → ℝ) :
    2 * ((B : ℝ) * (∑ i, q i * x i) - (∑ i, q i) * (∑ i, x i)) =
      ∑ i, ∑ j, (q i - q j) * (x i - x j) := by
  simp only [sub_mul, mul_sub, sum_sub_distrib, ← sum_mul, ← mul_sum,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc, ← mul_sum]
  ring

/-- Centered monotone targets correlate nonnegatively with any monotone sequence. -/
theorem sorted_corr_nonneg {x q : Fin B → ℝ} (hx : Monotone x) (hq : Monotone q)
    (hq0 : ∑ i, q i = 0) : 0 ≤ ∑ i, q i * x i := by
  by_cases hb : B = 0
  · subst hb; simp
  have hsum : 0 ≤ ∑ i, ∑ j, (q i - q j) * (x i - x j) := by
    refine sum_nonneg fun i _ => sum_nonneg fun j _ => ?_
    rcases le_total i j with hij | hji
    · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (hq hij)) (sub_nonpos.mpr (hx hij))
    · exact mul_nonneg (sub_nonneg.mpr (hq hji)) (sub_nonneg.mpr (hx hji))
  have h := corr_double_sum x q
  rw [hq0, zero_mul, sub_zero] at h
  have hB : (0 : ℝ) < B := by exact_mod_cast Nat.pos_of_ne_zero hb
  nlinarith

/-- Centered strictly increasing targets correlate strictly positively with any
non-constant monotone sequence. -/
theorem sorted_corr_pos {x q : Fin B → ℝ} (hx : Monotone x) (hq : StrictMono q)
    (hq0 : ∑ i, q i = 0) {i₀ j₀ : Fin B} (hne : x i₀ ≠ x j₀) :
    0 < ∑ i, q i * x i := by
  have pair_nonneg (i j : Fin B) : 0 ≤ (q i - q j) * (x i - x j) := by
    rcases le_total i j with hij | hji
    · exact mul_nonneg_of_nonpos_of_nonpos
        (sub_nonpos.mpr (hq.monotone hij)) (sub_nonpos.mpr (hx hij))
    · exact mul_nonneg (sub_nonneg.mpr (hq.monotone hji)) (sub_nonneg.mpr (hx hji))
  have ⟨i, j, hij⟩ : ∃ i j : Fin B, 0 < (q i - q j) * (x i - x j) := by
    rcases lt_trichotomy i₀ j₀ with hlt | rfl | hgt
    · exact ⟨j₀, i₀, mul_pos (sub_pos.mpr (hq hlt))
        (sub_pos.mpr (lt_of_le_of_ne (hx hlt.le) hne))⟩
    · exact absurd rfl hne
    · exact ⟨i₀, j₀, mul_pos (sub_pos.mpr (hq hgt))
        (sub_pos.mpr (lt_of_le_of_ne (hx hgt.le) hne.symm))⟩
  have hpos : 0 < ∑ a, ∑ b, (q a - q b) * (x a - x b) := by
    refine sum_pos' (fun a _ => sum_nonneg fun b _ => pair_nonneg a b) ⟨i, mem_univ i, ?_⟩
    exact sum_pos' (fun b _ => pair_nonneg i b) ⟨j, mem_univ j, hij⟩
  have h := corr_double_sum x q
  rw [hq0, zero_mul, sub_zero] at h
  have hB : (0 : ℝ) < B := by exact_mod_cast lt_of_le_of_lt (Nat.zero_le _) i₀.isLt
  nlinarith

/-- With centered strictly increasing targets and at least one non-constant slice,
SWD has a strictly negative right-hand slope at zero and beats any quadratic
invariance penalty for all sufficiently small positive scales. -/
theorem no_zero_local_min (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    (hq : StrictMono q) (hq0 : ∑ i, q i = 0)
    {m₀ : Fin M} {i₀ j₀ : Fin B} (hne : (X *ᵥ W m₀) i₀ ≠ (X *ᵥ W m₀) j₀)
    (c_inv l : ℝ) (hl : 0 < l) :
    ∃ ε > 0, ∀ a, 0 < a → a < ε →
      (1 - l) * c_inv * a ^ 2 + l * sliced (a • X) W q <
        l * sliced (0 : Matrix (Fin B) (Fin D) ℝ) W q := by
  have hm : 0 < M := lt_of_le_of_lt (Nat.zero_le _) m₀.isLt
  have hB : (0 : ℝ) < B := by exact_mod_cast lt_of_le_of_lt (Nat.zero_le _) i₀.isLt
  have hM : (0 : ℝ) < M := by exact_mod_cast hm
  let y (m : Fin M) := (X *ᵥ W m) ∘ Tuple.sort (X *ᵥ W m)
  have hnonneg (m : Fin M) : 0 ≤ (∑ i, q i * y m i) / B :=
    div_nonneg (sorted_corr_nonneg (Tuple.monotone_sort _) hq.monotone hq0) hB.le
  have hne' : y m₀ ((Tuple.sort (X *ᵥ W m₀)).symm i₀) ≠
      y m₀ ((Tuple.sort (X *ᵥ W m₀)).symm j₀) := by
    simpa [y] using hne
  have hm0_pos : 0 < (∑ i, q i * y m₀ i) / B :=
    div_pos (sorted_corr_pos (Tuple.monotone_sort _) hq hq0 hne') hB
  set c1 := (∑ m, (∑ i, q i * y m i) / B) / M
  set c2 := (∑ m, (∑ i, y m i ^ 2) / B) / M
  have hc1 : 0 < c1 := div_pos (sum_pos' (fun m _ => hnonneg m) ⟨m₀, mem_univ m₀, hm0_pos⟩) hM
  set K := |(1 - l) * c_inv + l * c2| + 1
  have hK : 0 < K := by positivity
  refine ⟨2 * l * c1 / K, by positivity, fun a ha hlt => ?_⟩
  rw [sliced_quad q X W hm ha.le, sliced_zero q W hm]
  have hbound : (1 - l) * c_inv + l * c2 ≤ K :=
    (le_abs_self _).trans (by linarith)
  have hstep : a * K < 2 * l * c1 := by
    have := mul_lt_mul_of_pos_right hlt hK
    rwa [div_mul_cancel₀ _ hK.ne'] at this
  have hquad : a * ((1 - l) * c_inv + l * c2) < 2 * l * c1 :=
    (mul_le_mul_of_nonneg_left hbound ha.le).trans_lt hstep
  nlinarith

end StableSSL.SWD
