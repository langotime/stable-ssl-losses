module

public import StableSSL.Spherical
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

open Finset Real

@[expose] public noncomputable section

namespace StableSSL.LogCoupling

variable {V B D : ℕ} {p f g ε I J : ℝ} {R S : Fin V → ℝ}

/-- I and R are the values after any clipping. -/
def loss (I p f : ℝ) (R : Fin V → ℝ) : ℝ :=
  -log I + p * ((∑ v, log (R v + f)) / V)

/-- Better coherence and smaller shifted penalties can only decrease the loss. -/
theorem mono (hp : 0 ≤ p) (hi : 0 < I) (hij : I ≤ J)
    (hr : ∀ v, 0 < R v + f) (hrs : ∀ v, R v + f ≤ S v + g) :
    loss J p f R ≤ loss I p g S :=
  add_le_add (neg_le_neg (log_le_log hi hij)) (mul_le_mul_of_nonneg_left
    (div_le_div_of_nonneg_right (sum_le_sum fun v _ => log_le_log (hr v) (hrs v))
      (Nat.cast_nonneg _)) hp)

theorem lower_bound (hv : 0 < V) (hi : I ≤ 1) (he : 0 < ε) (he' : ε ≤ 1)
    (hp : 0 ≤ p) (hf : 0 < f) (hr : ∀ v, 0 ≤ R v) :
    p * log f ≤ loss (max I ε) p f R := by
  have h := mono (R := fun _ : Fin V => 0) (S := R) (f := f) (g := f)
    hp (lt_max_of_lt_right he) (max_le hi he') (fun _ => by simpa using hf)
    (fun v => by simpa using hr v)
  simpa [loss, show (V : ℝ) ≠ 0 by positivity] using h

theorem ccpr_bound (G : Finset (Fin V)) (Z : Fin B → Fin V → Fin D → ℝ)
    (hb : 2 ≤ B) (hv : 2 ≤ V) (hg : G.Nonempty) (hz : ∀ i v, Z i v ⬝ᵥ Z i v ≤ 1)
    (hp : 0 ≤ p) (hf : 0 < f) :
    p * log f ≤ loss (max (coherence G Z) 1e-6) p f
      (fun v => CCPR.m2 (Matrix.of fun i => Z i v)) :=
  lower_bound (by omega) (coherence_bounds G Z (by omega) hv hg hz).2
    (by norm_num) (by norm_num) hp hf fun v =>
      (CCPR.m2_bounds _ hb (fun i => hz i v)).1

/-- Clipping is locally constant below its threshold. No derivative at a kink is assumed. -/
theorem clipped {x : ℝ → ℝ} {t : ℝ} (hc : ContinuousAt x t) (hx : x t < ε) :
    HasDerivAt (fun s => max (x s) ε) 0 t := by
  exact (hasDerivAt_const t ε).congr_of_eventuallyEq
    ((hc.eventually (gt_mem_nhds hx)).mono fun _ h => max_eq_right h.le)

/-- Effective weights along any smooth path through the post-clamp inputs. -/
theorem derivative {i : ℝ → ℝ} {r : Fin V → ℝ → ℝ} {t di : ℝ} {dr : Fin V → ℝ}
    (hi : HasDerivAt i di t) (hr : ∀ v, HasDerivAt (r v) (dr v) t)
    (h : 0 < i t) (hf : ∀ v, 0 < r v t + f) :
    HasDerivAt (fun s => loss (i s) p f (fun v => r v s))
      (-(di / i t) + p * ((∑ v, dr v / (r v t + f)) / V)) t :=
  (hi.log h.ne').neg.add (((HasDerivAt.fun_sum fun v _ =>
    ((hr v).add_const f).log (hf v).ne').div_const (V : ℝ)).const_mul p)

def normalize (ε : ℝ) (x : Fin D → ℝ) :=
  (max (√(x ⬝ᵥ x)) ε)⁻¹ • x

theorem normalized (he : 0 < ε) (x : Fin D → ℝ) :
    normalize ε x ⬝ᵥ normalize ε x ≤ 1 := by
  have hm : 0 < max (√(x ⬝ᵥ x)) ε := lt_max_of_lt_right he
  have h : 0 ≤ x ⬝ᵥ x := sum_nonneg fun _ _ => mul_self_nonneg _
  simp only [normalize, smul_dotProduct, dotProduct_smul, smul_eq_mul]
  have hle := pow_le_pow_left₀ (sqrt_nonneg (x ⬝ᵥ x)) (le_max_left _ ε) 2
  rw [sq_sqrt h] at hle
  field_simp
  exact hle

theorem rescale {a : ℝ} (ha : 0 < a) (x : Fin D → ℝ)
    (hx : ε ≤ √(x ⬝ᵥ x)) (hax : ε ≤ a * √(x ⬝ᵥ x)) :
    normalize ε (a • x) = normalize ε x := by
  have h : √((a • x) ⬝ᵥ (a • x)) = a * √(x ⬝ᵥ x) := by
    rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, ← sq,
      sqrt_mul (sq_nonneg a), sqrt_sq ha.le]
  rw [normalize, normalize, h, max_eq_left hx, max_eq_left hax, smul_smul,
    mul_inv_rev, mul_assoc, inv_mul_cancel₀ ha.ne', mul_one]

end StableSSL.LogCoupling
