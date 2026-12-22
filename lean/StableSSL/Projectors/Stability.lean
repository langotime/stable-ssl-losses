module

public import StableSSL.Projectors.Selection
public import Mathlib.Analysis.Matrix.Normed
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Deterministic perturbation bounds for two independently diagonalized
symmetric scores. The only gap required is at the decision boundary. -/
open Matrix Finset StableSSL.Covariance
open scoped Matrix.Norms.Frobenius
@[expose] public noncomputable section
namespace StableSSL.Projectors.Selection.Frame

variable {n : ℕ} (s t : Frame n) {P : Mat n}

theorem distance_sq (hp : Projection P) :
    ‖s.keep - P‖ ^ 2 =
      ∑ i, (s.bit i + s.weight P i - 2 * (s.bit i * s.weight P i)) := by
  have hs : ‖s.keep - P‖ ^ 2 = ((s.keep - P) * (s.keep - P)ᵀ).trace := by
    simpa only [conjTranspose_eq_transpose_of_trivial, RCLike.ofReal_real_eq_id,
      id_eq] using frobenius_norm_sq_eq_trace (s.keep - P)
  have ht : s.keep.trace = ∑ i, s.bit i := by rw [s.tr]; simp only [self_weight]
  have hb : (s.keep * P).trace = ∑ i, s.bit i * s.weight P i := s.pair _ _
  rw [hs, transpose_sub, s.projection.1, hp.1, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.mul_sub, hp.2, s.projection.2, trace_sub, trace_sub, trace_sub,
    trace_mul_comm P, ht, s.tr P, hb, sum_sub_distrib, sum_add_distrib, ← Finset.mul_sum]
  ring

theorem rank_distance (hp : Projection P) :
    |(s.keep.rank : ℝ) - P.rank| ≤ ‖s.keep - P‖ ^ 2 := by
  rw [distance_sq s hp, ← hp.trace, ← s.projection.trace, s.tr, s.tr P, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum ?_)
  intro i _
  obtain ⟨lo, hi⟩ := s.bounds hp.feasible i
  rw [s.self_weight, bit, abs_le]
  split <;> constructor <;> linarith

/-- A gap at zero turns score regret into squared subspace error. -/
theorem gap_bound (hp : Projection P) {δ : ℝ} (gap : ∀ i, δ ≤ |s.a i|) :
    δ * ‖s.keep - P‖ ^ 2 ≤ (s.score * s.keep).trace - (s.score * P).trace := by
  rw [distance_sq s hp, Finset.mul_sum, score, pair, pair, ← sum_sub_distrib]
  apply sum_le_sum
  intro i _
  obtain ⟨lo, hi⟩ := s.bounds hp.feasible i
  have h := gap i
  rw [self_weight, bit]
  split
  next hpos =>
    rw [abs_of_pos hpos] at h
    nlinarith [mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr hi)]
  next hn =>
    rw [abs_of_nonpos (le_of_not_gt hn)] at h
    nlinarith [mul_nonneg (sub_nonneg.mpr h) lo]

/-- Score regret has a bound even with ties. -/
theorem regret :
    (s.score * s.keep).trace - (s.score * t.keep).trace ≤
      ‖s.score - t.score‖ * ‖s.keep - t.keep‖ := by
  have h := norm_trace_mul_le_frobenius_norm (s.score - t.score) (s.keep - t.keep)
  rw [Real.norm_eq_abs, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
    trace_sub, trace_sub, trace_sub] at h
  exact le_trans (by linarith [t.optimal s.projection.feasible]) ((le_abs_self _).trans h)

theorem stability {δ : ℝ} (gap : ∀ i, δ ≤ |s.a i|) :
    δ * ‖s.keep - t.keep‖ ≤ ‖s.score - t.score‖ := by
  by_cases hz : s.keep = t.keep
  · rw [hz, sub_self, norm_zero, mul_zero]
    exact norm_nonneg _
  apply le_of_mul_le_mul_right _ (norm_pos_iff.mpr (sub_ne_zero.mpr hz))
  rw [mul_assoc, ← sq]
  exact (s.gap_bound t.projection gap).trans (s.regret t)

theorem same_rank {δ : ℝ} (gap : ∀ i, δ ≤ |s.a i|) (small : ‖s.score - t.score‖ < δ) :
    s.keep.rank = t.keep.rank := by
  have hd : ‖s.keep - t.keep‖ < 1 := by
    apply lt_of_mul_lt_mul_left _ (le_trans (norm_nonneg _) small.le)
    rw [mul_one]
    exact (s.stability t gap).trans_lt small
  have h := s.rank_distance t.projection
  have h1 : |(s.keep.rank : ℝ) - t.keep.rank| < 1 :=
    h.trans_lt (by nlinarith [norm_nonneg (s.keep - t.keep)])
  rw [abs_lt] at h1
  have ha : s.keep.rank < t.keep.rank + 1 := by
    exact_mod_cast (show (s.keep.rank : ℝ) < t.keep.rank + 1 by linarith)
  have hb : t.keep.rank < s.keep.rank + 1 := by
    exact_mod_cast (show (t.keep.rank : ℝ) < s.keep.rank + 1 by linarith)
  exact Nat.le_antisymm (Nat.le_of_lt_succ ha) (Nat.le_of_lt_succ hb)

end StableSSL.Projectors.Selection.Frame
