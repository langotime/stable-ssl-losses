module

public import StableSSL.Projectors.Selection
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Predict the second view in the full whitened space. Columns include
square-root probability weights. No independence assumption is needed here. -/
open Matrix Finset StableSSL.Covariance
@[expose] public noncomputable section
namespace StableSSL.Projectors.Selection

variable {n b : ℕ} {X Y : Matrix (Fin n) (Fin b) ℝ}
/-- Held-out whitening need not give identity on the selector fold. This
score also handles nonsymmetric cross moments and singular input moments. -/
theorem empirical_risk (X Y : Matrix (Fin n) (Fin b) ℝ)
    {P : Mat n} (hp : Projection P) :
    frobSq (P * X - Y) =
      frobSq Y - ((Y * Xᵀ + X * Yᵀ - X * Xᵀ) * P).trace := by
  have e : (P * X * (Xᵀ * P)).trace = (X * Xᵀ * P).trace := by
    rw [← Matrix.mul_assoc, trace_mul_cycle, ← Matrix.mul_assoc, hp.2,
      Matrix.mul_assoc, trace_mul_comm]
  have f : (P * X * Yᵀ).trace = (X * Yᵀ * P).trace := by
    rw [Matrix.mul_assoc, trace_mul_comm]
  rw [frobSq_trace, transpose_sub, transpose_mul, hp.1, Matrix.sub_mul,
    Matrix.mul_sub, Matrix.mul_sub, trace_sub, trace_sub, trace_sub, e, f,
    ← Matrix.mul_assoc Y, frobSq_trace, Matrix.sub_mul, Matrix.add_mul, trace_sub, trace_add]
  ring


/-- The finite weighted risk. Only the input needs identity second moment. -/
theorem expand (hx : X * Xᵀ = 1) (Y : Matrix (Fin n) (Fin b) ℝ) (B : Mat n) :
    frobSq (B * X - Y) = frobSq Y + frobSq B - 2 * ((Y * Xᵀ) * Bᵀ).trace := by
  have cross : (B * X * Yᵀ).trace = (Y * (Xᵀ * Bᵀ)).trace := by
    rw [← trace_transpose (B * X * Yᵀ), transpose_mul, transpose_mul, transpose_transpose]
  simp only [frobSq_trace, transpose_sub, transpose_mul, Matrix.sub_mul, Matrix.mul_sub,
    trace_sub, ← Matrix.mul_assoc, Matrix.mul_assoc B X Xᵀ, hx, mul_one]
  rw [cross, Matrix.mul_assoc Y]
  ring

/-- Without the projection constraint, shrink rather than threshold. -/
theorem soft_excess (hx : X * Xᵀ = 1) (Y : Matrix (Fin n) (Fin b) ℝ) (B : Mat n) :
    let C := Y * Xᵀ
    frobSq (B * X - Y) = frobSq (C * X - Y) + frobSq (B - C) := by
  intro C
  rw [expand hx, expand hx]
  have e : (B * Cᵀ).trace = (C * Bᵀ).trace := by
    rw [← trace_transpose (B * Cᵀ), transpose_mul, transpose_transpose]
  simp only [frobSq_trace, transpose_sub, Matrix.sub_mul, Matrix.mul_sub, trace_sub, e]
  dsimp [C]
  ring

namespace Frame

variable (s : Frame n)

def shifted : Frame n := { s with a := fun i => 2 * s.a i - 1 }

theorem shifted_score : s.shifted.score = 2 • s.score - 1 := by
  have e : diagonal (fun i => 2 * s.a i - 1) = (2 : ℕ) • diagonal s.a - 1 := by
    ext i j
    simp [diagonal_apply, Matrix.one_apply, two_smul]
    split <;> ring
  change s.U * diagonal (fun i => 2 * s.a i - 1) * s.Uᵀ = _
  rw [e, Matrix.mul_sub, mul_one, Matrix.sub_mul, s.right, two_smul,
    Matrix.mul_add, Matrix.add_mul, two_smul]
  rfl

theorem hard_risk (hx : X * Xᵀ = 1) (hc : Y * Xᵀ = s.score)
    {P : Mat n} (hp : Projection P) :
    frobSq (P * X - Y) = frobSq Y - (s.shifted.score * P).trace := by
  rw [expand hx, hc, frobSq_trace P, hp.1, hp.2, shifted_score, two_smul,
    Matrix.sub_mul, Matrix.add_mul, one_mul, trace_sub, trace_add]
  ring

/-- Includes equality at a half, empty selection and the all-retained case. -/
theorem reconstruct (hx : X * Xᵀ = 1) (hc : Y * Xᵀ = s.score) :
    let P := s.shifted.keep
    Projection P ∧ P.rank = #{i | 1 / 2 < s.a i} ∧
    ∀ Q, Projection Q → frobSq (P * X - Y) ≤ frobSq (Q * X - Y) ∧
      (frobSq (Q * X - Y) = frobSq (P * X - Y) → P.rank ≤ Q.rank) := by
  refine ⟨s.shifted.projection, ?_, ?_⟩
  · rw [width]
    have e (i : Fin n) : 0 < s.shifted.a i ↔ 1 / 2 < s.a i := by
      change 0 < 2 * s.a i - 1 ↔ _
      constructor <;> intro h <;> linarith
    simp only [e]
  · intro Q h
    rw [s.hard_risk hx hc s.shifted.projection, s.hard_risk hx hc h]
    exact ⟨sub_le_sub_left (s.shifted.optimal h.feasible) _,
      fun he => s.shifted.min_rank h (by linarith)⟩

end Frame
end StableSSL.Projectors.Selection
