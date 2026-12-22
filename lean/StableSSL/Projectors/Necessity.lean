module

public import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! A frozen-feature feasibility question. The margins are task specifications,
not decision thresholds for an experiment. -/
@[expose] public noncomputable section
namespace StableSSL.Projectors

variable {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A positive pair x,y and a semantic contrast x,z at the deployed input. -/
def feasible (g : E → F) (x y z : E) (ε m : ℝ) : Prop :=
  ‖g x - g y‖ ≤ ε ∧ m ≤ ‖g x - g z‖

omit [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedSpace ℝ F] in
theorem constant_fails (x y z : E) (b : F) {ε m : ℝ} (hm : 0 < m) :
    ¬ feasible (fun _ => b) x y z ε m := by
  intro h
  exact hm.not_ge (by simpa using h.2)

omit [NormedSpace ℝ E] in
theorem identity_iff (x y z : E) (ε m : ℝ) :
    feasible id x y z ε m ↔ ‖x - y‖ ≤ ε ∧ m ≤ ‖x - z‖ := Iff.rfl

theorem uniform_obstruction (x y z : E) {ε m : ℝ} (hm : ε < m)
    (h : ‖x - z‖ ≤ ‖x - y‖) (c : ℝ) :
    ¬ feasible (fun t => c • t) x y z ε m := by
  rintro ⟨a, b⟩
  rw [← smul_sub, norm_smul] at a b
  exact hm.not_ge (b.trans ((mul_le_mul_of_nonneg_left h (norm_nonneg _)).trans a))

omit [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedSpace ℝ F] in
theorem incompatible {x y z : E} (g : E → F) {ε m : ℝ} (h : ε < m)
    (a : feasible g x y z ε m) : ¬ feasible g x z y ε m :=
  fun b => h.not_ge (b.2.trans a.1)

/-- Both tasks have a fixed solution. No single function handles both.
Task information is necessary, but learning weights is only one option. -/
theorem task_order :
    let o : ℝ × ℝ := (0, 0)
    let a : ℝ × ℝ := (1, 0)
    let b : ℝ × ℝ := (0, 1)
    feasible (LinearMap.snd ℝ ℝ ℝ) o a b 0 1 ∧
    feasible (LinearMap.fst ℝ ℝ ℝ) o b a 0 1 ∧
    ¬ ∃ g : ℝ × ℝ → ℝ, feasible g o a b 0 1 ∧ feasible g o b a 0 1 := by
  dsimp only
  refine ⟨by norm_num [feasible], by norm_num [feasible], ?_⟩
  rintro ⟨g, h, k⟩
  exact zero_lt_one.not_ge (k.2.trans h.1)

/-- For an exclusion certificate, compare the margin to the bound. Express a
required difference as a combination of differences suppressed by the loss. -/
theorem linear_margin {ι : Type} [Fintype ι] (W : E →ₗ[ℝ] F)
    (u : ι → E) (a : ι → ℝ) (v : E) (h : v = ∑ i, a i • u i)
    {ε m : ℝ} (hs : ∀ i, ‖W (u i)‖ ≤ ε) (hm : m ≤ ‖W v‖) :
    m ≤ (∑ i, |a i|) * ε := by
  rw [h, map_sum] at hm
  rw [Finset.sum_mul]
  refine hm.trans (norm_sum_le_of_le _ fun i _ => ?_)
  rw [map_smul, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (hs i) (abs_nonneg _)

theorem residual_margin {ι : Type} [Fintype ι] (W : E →ₗ[ℝ] F)
    (u : ι → E) (a : ι → ℝ) (v r : E) (h : v = (∑ i, a i • u i) + r)
    {ε m L : ℝ} (hs : ∀ i, ‖W (u i)‖ ≤ ε) (hm : m ≤ ‖W v‖)
    (hr : ‖W r‖ ≤ L * ‖r‖) : m ≤ (∑ i, |a i|) * ε + L * ‖r‖ := by
  rw [h, map_add] at hm
  exact hm.trans ((norm_add_le _ _).trans
    (add_le_add (linear_margin W u a _ rfl hs le_rfl) hr))

/-- Positive pair +1,-1 versus semantic anchor 0. A bias cancels.
This rules out affine heads of every output dimension. -/
theorem affine_obstruction (W : ℝ →ₗ[ℝ] F) (b : F) {ε m : ℝ} (h : ε < 2 * m) :
    ¬ feasible (fun t => W t + b) 1 (-1) 0 ε m := by
  rintro ⟨p, q⟩
  simp only [add_sub_add_right_eq_sub, map_zero, sub_zero, map_neg, sub_neg_eq_add] at p q
  rw [← two_smul ℝ, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0:ℝ) < 2)] at p
  linarith

theorem affine_boundary {m : ℝ} (hm : 0 < m) :
    feasible (fun t : ℝ => m * t) 1 (-1) 0 (2*m) m := by
  simp only [feasible, mul_one, mul_neg, sub_neg_eq_add, ← two_mul, mul_zero, sub_zero,
    Real.norm_eq_abs, abs_of_pos hm, abs_of_pos (mul_pos (by norm_num : (0:ℝ) < 2) hm),
    le_refl, and_self]

/-- Two ReLU units suffice and the result is 1-Lipschitz. -/
theorem fold :
    let g := fun t : ℝ => max t 0 + max (-t) 0
    feasible g 1 (-1) 0 0 1 ∧ ∀ a b, ‖g a - g b‖ ≤ ‖a - b‖ := by
  have eq (t : ℝ) : max t 0 + max (-t) 0 = |t| := by
    rcases le_total t 0 with h | h
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h), zero_add, abs_of_nonpos h]
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), add_zero, abs_of_nonneg h]
  dsimp only
  refine ⟨by norm_num [feasible], fun a b => ?_⟩
  rw [eq, eq, Real.norm_eq_abs, Real.norm_eq_abs]
  exact abs_abs_sub_abs_le_abs_sub a b

theorem scaled_fold {m : ℝ} (hm : 0 < m) :
    feasible (fun t : ℝ => m * |t|) 1 (-1) 0 0 m ∧
    ∀ a b : ℝ, ‖m * |a| - m * |b|‖ ≤ m * ‖a - b‖ := by
  refine ⟨by simp [feasible, abs_of_pos hm], fun a b => ?_⟩
  rw [← mul_sub, Real.norm_eq_abs, abs_mul, abs_of_pos hm, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left (abs_abs_sub_abs_le_abs_sub _ _) hm.le

end StableSSL.Projectors
