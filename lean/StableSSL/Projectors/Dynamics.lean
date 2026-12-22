module

public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Plain gradient steps on a pair and simultaneous two-layer updates. -/
open Submodule ContinuousLinearMap Matrix

@[expose] public noncomputable section
namespace StableSSL.Projectors

variable {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup F] [InnerProductSpace ℝ F]

section Pair
variable (K : Submodule ℝ E) [K.HasOrthogonalProjection]
local notation "P" => K.starProjection

theorem project_twice (x : E) : P (P x) = P x :=
  starProjection_eq_self_iff.mpr (K.orthogonalProjectionOnto x).property

/-- Slope on any differentiable difference path. -/
theorem pair_slope {d : ℝ → E} {v : E} {t : ℝ} (hd : HasDerivAt d v t) :
    HasDerivAt (fun a => ‖P (d a)‖ ^ 2 / 2) (inner ℝ (P (d t)) v) t := by
  have h := ((K.starProjection.hasFDerivAt.comp_hasDerivAt t hd).norm_sq).div_const 2
  simp only [Function.comp_apply, ← K.inner_starProjection_left_eq_right,
    project_twice, mul_div_cancel_left₀ _ (by norm_num : (2:ℝ) ≠ 0)] at h
  exact h

/-- Both features are independent variables and both move on this step. -/
theorem free_step (x y : E) (η : ℝ) :
    let u := η • P (x - y)
    let d := (x - u) - (y + u)
    (x - u) + (y + u) = x + y ∧
    P d = (1 - 2 * η) • P (x - y) ∧ d - P d = (x - y) - P (x - y) := by
  dsimp only
  simp only [map_sub, map_add, map_smul, project_twice]
  exact ⟨by module, by module, by module⟩

theorem contraction {η : ℝ} : |1 - 2 * η| < 1 ↔ 0 < η ∧ η < 1 := by
  rw [abs_lt]
  constructor <;> rintro ⟨h, k⟩ <;> constructor <;> linarith

theorem visible_contracts (x y : E) {η : ℝ} (hη : 0 < η ∧ η < 1)
    (hne : P (x - y) ≠ 0) :
    ‖P ((x - η • P (x-y)) - (y + η • P (x-y)))‖ < ‖P (x-y)‖ := by
  rw [(free_step K x y η).2.1, norm_smul, Real.norm_eq_abs]
  exact mul_lt_of_lt_one_left (norm_pos_iff.mpr hne) (contraction.mpr hη)

variable [CompleteSpace E] [CompleteSpace F]

/-- The gradient for a differentiable shared encoder is A* P d where A
is the derivative of the *difference*. -/
theorem shared_slope {d : F → E} {θ u : F} {A : F →L[ℝ] E}
    (hd : HasFDerivAt d A θ) {p : ℝ → F} {t : ℝ}
    (hp : HasDerivAt p u t) (he : p t = θ) :
    HasDerivAt (fun a => ‖P (d (p a))‖ ^ 2 / 2)
      (inner ℝ (adjoint A (P (d θ))) u) t := by
  subst θ
  rw [adjoint_inner_left]
  exact pair_slope K (hd.comp_hasDerivAt t hp)

/-- On a nonlinear path, only the velocity is asserted. -/
theorem local_step {d : F → E} {θ : F} {A : F →L[ℝ] E} (hd : HasFDerivAt d A θ) :
    HasDerivAt (fun a : ℝ => d (θ - a • adjoint A (P (d θ))))
      (-(A (adjoint A (P (d θ))))) 0 := by
  let g := adjoint A (P (d θ))
  have hp : HasDerivAt (fun a : ℝ => θ - a • g) (-g) 0 := by
    simpa using (hasDerivAt_const (0:ℝ) θ).fun_sub ((hasDerivAt_id' (0:ℝ)).smul_const g)
  have h : HasFDerivAt d A (θ - (0:ℝ) • g) := by simpa
  simpa only [Function.comp_def, map_neg] using h.comp_hasDerivAt 0 hp

def step (A : F →L[ℝ] E) (η : ℝ) (d : E) : E :=
  d - η • A (adjoint A (P d))

theorem affine_step (A : F →L[ℝ] E) (η : ℝ) (θ : F) (b : E) :
    A (θ - η • adjoint A (P (A θ + b))) + b = step K A η (A θ + b) := by
  rw [map_sub, map_smul, step]
  abel

/-- Preservation for every ambient difference (equivalently, every bias). -/
theorem preservation_iff (A : F →L[ℝ] E) {η : ℝ} (hη : η ≠ 0) :
    (∀ d, step K A η d - P (step K A η d) = d - P d) ↔
    ∀ d, A (adjoint A (P d)) ∈ K := by
  have h (d : E) : step K A η d - P (step K A η d) =
      (d - P d) - η • (A (adjoint A (P d)) - P (A (adjoint A (P d)))) := by
    simp only [step, map_sub, map_smul, smul_sub]
    abel
  simp only [h, sub_eq_self, smul_eq_zero, hη, false_or, sub_eq_zero,
    eq_comm (a := A _), starProjection_eq_self_iff]

end Pair

/-- Testing all parameters with one fixed offset already suffices.
For an orthogonal projection P, T A = 0 implies T Tᵀ = 0 for T = Q A Aᵀ P. -/
theorem fixed_bias_iff {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (P Q : Matrix (Fin m) (Fin m) ℝ) (hs : Pᵀ = P) (hp : P * P = P) (b : Fin m → ℝ) :
    let T := Q * A * Aᵀ * P
    (∀ x, T *ᵥ (A *ᵥ x + b) = 0) ↔ T = 0 := by
  intro T
  constructor
  · intro h
    have hb := h 0
    rw [mulVec_zero, zero_add] at hb
    have ta : T * A = 0 := by
      apply Matrix.mulVec_injective
      funext x
      simpa only [mulVec_add, hb, add_zero, mulVec_mulVec, zero_mulVec] using h x
    have tt : T * Tᵀ = 0 := by
      calc
        _ = T * (P * A * Aᵀ * Qᵀ) := by
          dsimp only [T]
          simp only [transpose_mul, transpose_transpose, hs, Matrix.mul_assoc]
        _ = (T * P) * A * Aᵀ * Qᵀ := by simp only [Matrix.mul_assoc]
        _ = 0 := by
          have tp : T * P = T := by
            unfold T
            rw [Matrix.mul_assoc, hp]
          rw [tp, ta, Matrix.zero_mul, Matrix.zero_mul]
    ext i j
    have hrow : T i ⬝ᵥ T i = 0 := congrArg (fun M => M i i) tt
    exact congrFun (dotProduct_self_eq_zero.mp hrow) j
  · intro h
    simp [h]

/-- Exact finite-step balance drift for a loss on WU with matrix gradient G.
No separate penalties, weight decay or momentum. -/
theorem balance {i j k : Type} [Fintype i] [Fintype j] [Fintype k]
    (W : Matrix k j ℝ) (U : Matrix j i ℝ) (G : Matrix k i ℝ) (η : ℝ) :
    let B := G * Uᵀ
    let A := Wᵀ * G
    let w := W - η • B
    let u := U - η • A
    wᵀ * w - u * uᵀ = Wᵀ * W - U * Uᵀ + η ^ 2 • (Bᵀ * B - A * Aᵀ) := by
  dsimp only
  simp only [transpose_sub, transpose_smul, transpose_mul, transpose_transpose,
    Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc,
    smul_sub, smul_smul, sq]
  abel

/-- Simultaneous factor updates induce left and right preconditioning
of the end-to-end gradient plus a finite step term. -/
theorem joint_product {i j k : Type} [Fintype i] [Fintype j] [Fintype k]
    (W : Matrix k j ℝ) (U : Matrix j i ℝ) (G : Matrix k i ℝ) (η : ℝ) :
    (W - η • (G * Uᵀ)) * (U - η • (Wᵀ * G)) =
      W * U - η • (G * (Uᵀ * U) + (W * Wᵀ) * G) + η ^ 2 • (G * Uᵀ * (Wᵀ * G)) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.mul_assoc, smul_sub, smul_add, smul_smul, sq]
  abel

/-- Balanced linear factors square the encoder's right Gram. -/
theorem progressive {i j k : Type} [DecidableEq i] [Fintype i] [Fintype j] [Fintype k]
    (W : Matrix k j ℝ) (U : Matrix j i ℝ) (h : Wᵀ * W = U * Uᵀ) :
    (W * U)ᵀ * (W * U) = (Uᵀ * U) ^ 2 := by
  rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Wᵀ, h, sq]
  simp only [Matrix.mul_assoc]

/-- Coordinate illustration with difference (t,t) and scalar loss on the first coordinate. -/
theorem coupled_example (t η : ℝ) (he : η ≠ 0) (ht : t ≠ 0) :
    HasDerivAt (fun a : ℝ => a^2 / 2) t t ∧
      (t - η*t, t - η*t).2 ≠ (t,t).2 := by
  constructor
  · convert ((hasDerivAt_id' t).pow 2).div_const 2 using 1
    norm_num
  · exact fun h => mul_ne_zero he ht (sub_eq_self.mp h)

end StableSSL.Projectors
