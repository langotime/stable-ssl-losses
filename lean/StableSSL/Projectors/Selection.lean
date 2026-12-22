module

public import StableSSL.Covariance
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Trace
import Mathlib.Tactic.Linarith

/-! Optimize a trace over all positive contractions. Zero modes cost nothing
and are discarded by the minimum-rank orthogonal optimizer. -/
open Matrix Finset StableSSL.Covariance
@[expose] public noncomputable section
namespace StableSSL.Projectors.Selection

variable {n : ℕ}

def Projection (P : Mat n) := Pᵀ = P ∧ P * P = P

def Feasible (M : Mat n) := M.PosSemidef ∧ (1 - M).PosSemidef

theorem Projection.feasible {P : Mat n} (h : Projection P) : Feasible P := by
  have aux (A : Mat n) (hs : Aᵀ = A) (hi : A * A = A) : A.PosSemidef := by
    simpa only [conjTranspose_eq_transpose_of_trivial, hs, hi] using
      posSemidef_conjTranspose_mul_self A
  exact ⟨aux P h.1 h.2, aux _ (by rw [transpose_sub, transpose_one, h.1])
    (by rw [Matrix.mul_sub, mul_one, Matrix.sub_mul, one_mul, h.2, sub_self, sub_zero])⟩

theorem Projection.trace {P : Mat n} (h : Projection P) : P.trace = P.rank := by
  have hi : IsIdempotentElem P.mulVecLin := by
    change P.mulVecLin ∘ₗ P.mulVecLin = P.mulVecLin
    rw [← Matrix.mulVecLin_mul, h.2]
  rw [← Matrix.trace_mulVecLin_eq, (LinearMap.IsIdempotentElem.isProj_range _ hi).trace,
    ← finrank_range_mulVecLin]

structure Frame (n : ℕ) where
  U : Mat n
  a : Fin n → ℝ
  left : Uᵀ * U = 1
  right : U * Uᵀ = 1

namespace Frame

variable (s : Frame n)

def synth (v : Fin n → ℝ) : Mat n := s.U * diagonal v * s.Uᵀ
def score := s.synth s.a
def bit (i : Fin n) : ℝ := if 0 < s.a i then 1 else 0
def keep := s.synth s.bit
def weight (M : Mat n) (i : Fin n) := (s.Uᵀ * M * s.U) i i

theorem spectral {A : Mat n} (h : A.IsHermitian) : ∃ s : Frame n, s.score = A := by
  refine ⟨⟨h.eigenvectorUnitary, h.eigenvalues, ?_, ?_⟩, ?_⟩
  · simpa only [Unitary.coe_star, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
      using Unitary.coe_star_mul_self h.eigenvectorUnitary
  · simpa only [Unitary.coe_star, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
      using Unitary.coe_mul_star_self h.eigenvectorUnitary
  · simpa only [score, synth, Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
      conjTranspose_eq_transpose_of_trivial, RCLike.ofReal_real_eq_id, Function.id_comp]
      using h.spectral_theorem.symm

theorem projection : Projection s.keep := by
  constructor
  · simp only [keep, synth, transpose_mul, diagonal_transpose, transpose_transpose,
      Matrix.mul_assoc]
  · have hb : (fun i => s.bit i * s.bit i) = s.bit := by
      funext i
      unfold bit
      split <;> simp
    simp only [keep, synth, Matrix.mul_assoc, ← Matrix.mul_assoc s.Uᵀ, s.left, one_mul,
      ← Matrix.mul_assoc (diagonal s.bit) (diagonal s.bit), diagonal_mul_diagonal, hb]

theorem bounds {M : Mat n} (h : Feasible M) (i : Fin n) :
    0 ≤ s.weight M i ∧ s.weight M i ≤ 1 := by
  have aux {X : Mat n} (hx : X.PosSemidef) : 0 ≤ s.weight X i := by
    simpa only [weight, conjTranspose_eq_transpose_of_trivial] using
      (hx.conjTranspose_mul_mul_same s.U).diag_nonneg (i := i)
  refine ⟨aux h.1, ?_⟩
  simpa only [weight, Matrix.mul_sub, Matrix.sub_mul, mul_one, s.left, Matrix.sub_apply,
    one_apply_eq, sub_nonneg] using aux h.2

theorem tr (M : Mat n) : M.trace = ∑ i, s.weight M i := by
  change _ = (s.Uᵀ * M * s.U).trace
  rw [trace_mul_cycle, s.right, one_mul]

theorem pair (v : Fin n → ℝ) (M : Mat n) :
    (s.synth v * M).trace = ∑ i, v i * s.weight M i := by
  rw [synth, Matrix.mul_assoc, trace_mul_cycle, trace_mul_comm]
  simp only [trace, diag_apply, diagonal_mul, weight, Matrix.mul_assoc]

theorem self_weight (i : Fin n) : s.weight s.keep i = s.bit i := by
  simp only [weight, keep, synth, Matrix.mul_assoc, ← Matrix.mul_assoc s.Uᵀ, s.left,
    one_mul, mul_one, diagonal_apply_eq]

theorem width : s.keep.rank = #{i | 0 < s.a i} := by
  suffices (s.keep.rank : ℝ) = (#{i | 0 < s.a i} : ℝ) by exact_mod_cast this
  rw [← s.projection.trace, s.tr]
  simp [self_weight, bit]

/-- Rectangular realization with exactly the selected rows. -/
def head : Matrix {i // 0 < s.a i} (Fin n) ℝ := of fun k i => s.U i k.val

theorem factor : s.headᵀ * s.head = s.keep := by
  ext i j
  rw [keep, synth, Matrix.mul_apply, Matrix.mul_apply]
  simp only [head, of_apply, transpose_apply, mul_diagonal]
  rw [← sum_subtype (univ.filter fun k => 0 < s.a k) (by simp) (fun k => s.U i k * s.U j k),
    sum_filter]
  apply sum_congr rfl
  intro k _
  unfold bit
  split <;> simp_all

theorem local_le {M : Mat n} (h : Feasible M) (i : Fin n) :
    s.a i * s.weight M i ≤ s.a i * s.weight s.keep i := by
  rw [self_weight, bit]
  split
  next hp => exact mul_le_mul_of_nonneg_left (s.bounds h i).2 hp.le
  next hn => exact mul_le_mul_of_nonpos_left (s.bounds h i).1 (le_of_not_gt hn)

/-- No commutativity assumption on the competing metric. -/
theorem optimal {M : Mat n} (h : Feasible M) :
    (s.score * M).trace ≤ (s.score * s.keep).trace := by
  rw [score, pair, pair]
  exact sum_le_sum fun i _ => s.local_le h i

theorem min_rank {P : Mat n} (h : Projection P)
    (e : (s.score * P).trace = (s.score * s.keep).trace) : s.keep.rank ≤ P.rank := by
  rw [score, pair, pair] at e
  have eq := (sum_eq_sum_iff_of_le (fun i _ => s.local_le h.feasible i)).mp e
  suffices (s.keep.rank : ℝ) ≤ P.rank by exact_mod_cast this
  rw [← s.projection.trace, ← h.trace, s.tr, s.tr P]
  apply sum_le_sum
  intro i hi
  by_cases hp : 0 < s.a i
  · exact (mul_left_cancel₀ hp.ne' (eq i hi)).ge
  · rw [self_weight, bit, ite_eq_right hp]
    exact (s.bounds h.feasible i).1

theorem identity_iff : (s.score * 1).trace = (s.score * s.keep).trace ↔
    ∀ i, 0 ≤ s.a i := by
  have h : Projection (1 : Mat n) := ⟨transpose_one, one_mul _⟩
  have h1 (i : Fin n) : s.weight 1 i = 1 := by simp [weight, s.left]
  rw [score, pair, pair, sum_eq_sum_iff_of_le (fun i _ => s.local_le h.feasible i)]
  constructor
  · intro eq i
    by_contra! hn
    specialize eq i (mem_univ i)
    simp [h1, self_weight, bit, not_lt.mpr hn.le, hn.ne] at eq
  · intro ha i _
    rw [h1, self_weight, bit]
    split
    · rfl
    next hn => rw [le_antisymm (le_of_not_gt hn) (ha i), zero_mul, zero_mul]

end Frame
end StableSSL.Projectors.Selection
