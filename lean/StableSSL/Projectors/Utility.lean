module

public import StableSSL.Projectors.Selection
public import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith

/-! First variation of encoder risk under a plain gradient step.
Differentiate in the parameter space, with the head fixed. -/
open Matrix StableSSL.Covariance
@[expose] public noncomputable section
namespace StableSSL.Projectors.Selection

variable {n b : ℕ} {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [CompleteSpace E]

def agree (A : E → Mat n) (M : Mat n) (x : E) := (A x * M).trace / 2

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E] in
/-- Columns of Δ are weighted differences. The metric of a rectangular
head is WᵀW, including when rows of W are not orthogonal. -/
theorem head_agree {d : Type} [Fintype d] (Δ : E → Matrix (Fin n) (Fin b) ℝ)
    (W : Matrix d (Fin n) ℝ) (x : E) :
    agree (fun z => Δ z * (Δ z)ᵀ) (Wᵀ * W) x = ((W * Δ x) * (W * Δ x)ᵀ).trace / 2 := by
  rw [agree, transpose_mul, ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    trace_mul_cycle]
  simp only [Matrix.mul_assoc]

theorem gradient_line {f : E → ℝ} {x g : E} (hf : HasGradientAt f g x) (u : E) :
    HasDerivAt (fun t : ℝ => f (x + t • u)) (inner ℝ g u) 0 := by
  have hp : HasDerivAt (fun t : ℝ => x + t • u) u 0 := by
    simpa using (hasDerivAt_const (0:ℝ) x).fun_add ((hasDerivAt_id' (0:ℝ)).smul_const u)
  have h : HasGradientAt f g (x + (0 : ℝ) • u) := by simpa
  exact h.hasFDerivAt.comp_hasDerivAt 0 hp

/-- Entrywise directional derivative. No choice of matrix norm required. -/
def Along (A : E → Mat n) (x r : E) (G : Mat n) :=
  ∀ i j, HasDerivAt (fun t : ℝ => A (x + t • r) i j) (G i j) 0

variable {A : E → Mat n} {x r g : E} {G M : Mat n} {R : E → ℝ}

omit [CompleteSpace E] in
theorem Along.trace_loss (h : Along A x r G) (M : Mat n) :
    HasDerivAt (fun t : ℝ => agree A M (x + t • r)) ((G * M).trace / 2) 0 := by
  unfold agree
  apply HasDerivAt.div_const
  simp only [trace, diag_apply, Matrix.mul_apply]
  apply HasDerivAt.fun_sum
  intro i _
  apply HasDerivAt.fun_sum
  intro j _
  exact (h i j).mul_const _

def gain (R : E → ℝ) (x g : E) (t : ℝ) := R x - R (x - t • g)

/-- The slope of improvement at zero, not the change at finite step size. -/
theorem utility (hr : HasGradientAt R r x) (ha : Along A x r G)
    (hg : HasGradientAt (agree A M) g x) :
    HasDerivAt (gain R x g) ((G * M).trace / 2) 0 := by
  have he := (gradient_line hg r).unique (ha.trace_loss M)
  have hd := (hasDerivAt_const (0:ℝ) (R x)).fun_sub (gradient_line hr (-g))
  rw [← he, real_inner_comm]
  unfold gain
  simpa only [smul_neg, ← sub_eq_add_neg, inner_neg_right, zero_sub, neg_neg] using hd

theorem Frame.best_step (s : Frame n) (hr : HasGradientAt R r x)
    (ha : Along A x r s.score) (hg : HasGradientAt (agree A s.keep) g x) :
    (∀ M : Mat n, ∀ v, Feasible M → HasGradientAt (agree A M) v x →
      deriv (gain R x v) 0 ≤ deriv (gain R x g) 0) ∧
    (∀ v, HasGradientAt (agree A 1) v x →
      (deriv (gain R x v) 0 = deriv (gain R x g) 0 ↔ ∀ i, 0 ≤ s.a i)) := by
  constructor
  · intro M v hm hv
    rw [(utility hr ha hv).deriv, (utility hr ha hg).deriv]
    exact div_le_div_of_nonneg_right (s.optimal hm) (by norm_num)
  · intro v hv
    rw [(utility hr ha hv).deriv, (utility hr ha hg).deriv, ← s.identity_iff]
    constructor <;> intro h <;> linarith

end StableSSL.Projectors.Selection
