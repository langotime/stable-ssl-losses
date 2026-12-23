module

public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Projecting out the affine component of a moving cosine matrix.
Use centered entries on a fixed nonmatch support for the regression.
The gap may use a different support. -/
@[expose] public noncomputable section
namespace StableSSL.Projectors.Stretch

/-- Least-squares error in terms of the centered second moments. -/
def err (xx xy yy b : ℝ) : ℝ := yy - 2 * b * xy + b ^ 2 * xx

theorem excess {xx : ℝ} (h : 0 < xx) (xy yy b : ℝ) :
    err xx xy yy b - err xx xy yy (xy / xx) = xx * (b - xy / xx) ^ 2 := by
  unfold err
  field_simp
  ring

theorem unique_min {xx : ℝ} (h : 0 < xx) (xy yy b : ℝ) (hne : b ≠ xy / xx) :
    err xx xy yy (xy / xx) < err xx xy yy b := by
  apply sub_pos.mp
  rw [excess h]
  exact mul_pos h (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))

/-- The initial gaps for two contrasts have opposite signs. -/
theorem reversed {g k b₁ b₂ : ℝ} (hg : 0 < g) (hk : k < 0) (hb : b₁ < b₂) :
    b₁ * g < b₂ * g ∧ b₂ * k < b₁ * k :=
  ⟨mul_lt_mul_of_pos_right hb hg, mul_lt_mul_of_neg_right hb hk⟩

def residual (g b g₀ σ : ℝ) := (g - b * g₀) / σ

theorem scale_invariant (g b g₀ σ : ℝ) {a : ℝ} (ha : 0 < a) :
    residual (a*g) (a*b) g₀ (a*σ) = residual g b g₀ σ := by
  unfold residual
  rw [mul_assoc a b, ← mul_sub, mul_div_mul_left _ _ ha.ne']

/-- No derivative of the scale survives at the common initial point.
The slope is xy / xx and the moving cross moment starts at xx. -/
theorem first_variation {g xy σ : ℝ → ℝ} {dg dxy dσ xx : ℝ}
    (h : 0 < xx) (hc : xy 0 = xx) (hs : 0 < σ 0)
    (hg : HasDerivAt g dg 0) (hxy : HasDerivAt xy dxy 0) (hσ : HasDerivAt σ dσ 0) :
    HasDerivAt (fun t => residual (g t) (xy t / xx) (g 0) (σ t))
      ((dg - dxy / xx * g 0) / σ 0) 0 := by
  have H := (hg.sub ((hxy.div_const xx).mul_const (g 0))).div hσ hs.ne'
  convert H using 1
  · rfl
  simp only [Pi.sub_apply, hc, div_self h.ne', one_mul, sub_self, zero_mul, sub_zero]
  field_simp

end StableSSL.Projectors.Stretch
