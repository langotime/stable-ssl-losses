module

public import StableSSL.SIGReg
public import StableSSL.Spherical
public import Mathlib.Probability.Independence.Integration
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open Finset Real MeasureTheory ProbabilityTheory

@[expose] public noncomputable section

namespace StableSSL

variable {B M D : ℕ} {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Both moment estimators average over ordered pairs without the diagonal. -/
private theorem pair_mean (K : Ω → Fin B → Fin B → ℝ) (hb : 2 ≤ B) (m : ℝ)
    (hi : ∀ i j, Integrable (fun ω => K ω i j) μ)
    (hp : ∀ i j, i ≠ j → (∫ ω, K ω i j ∂μ) = m) :
    (∫ ω, (∑ i, ∑ j ∈ univ.erase i, K ω i j) / (B * (B - 1 : ℝ)) ∂μ) = m := by
  have hB : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi i j]
  have row (i : Fin B) : (∫ ω, ∑ j ∈ univ.erase i, K ω i j ∂μ) = (B - 1 : ℝ) * m := by
    rw [integral_finsetSum _ fun j _ => hi i j,
      sum_congr rfl (fun j hj => hp i j (mem_erase.mp hj).1.symm)]
    simp [card_erase_of_mem, Nat.cast_sub (show 1 ≤ B by omega)]
  simp only [row, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

theorem CCPR.expected_m2 [IsProbabilityMeasure μ] (X : Ω → Matrix (Fin B) (Fin D) ℝ)
    (hb : 2 ≤ B) (hx : ∀ i, Measurable (fun ω => X ω i))
    (hu : ∀ ω i, X ω i ⬝ᵥ X ω i ≤ 1) (m : ℝ)
    (hp : ∀ i j, i ≠ j → (∫ ω, (X ω i ⬝ᵥ X ω j) ^ 2 ∂μ) = m) :
    (∫ ω, CCPR.m2 (X ω) ∂μ) = m := by
  apply pair_mean (fun ω i j => (X ω i ⬝ᵥ X ω j) ^ 2) hb m _ hp
  intro i j
  refine (integrable_const (1 : ℝ)).mono' (by unfold dotProduct; fun_prop) ?_
  exact Filter.Eventually.of_forall fun ω => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact dot_sq_le_one (hu ω i) (hu ω j)

namespace SIGReg

/-- The real implementation is exactly the squared complex ECF discrepancy. -/
theorem ecf (x : Fin B → ℝ) (t : ℝ) :
    let z := (∑ i, Complex.exp (((t * x i : ℝ) : ℂ) * Complex.I)) / ((B : ℝ) : ℂ)
    plugin x t = B * ‖z - phi t‖ ^ 2 * phi t := by
  intro z
  have hz : z.re = re x t ∧ z.im = im x t := by
    unfold z re im
    rw [Complex.div_ofReal_re, Complex.div_ofReal_im]
    simp [Complex.re_sum, Complex.im_sum, Complex.exp_mul_I, -Complex.ofReal_mul, Complex.cos_ofReal_re, Complex.sin_ofReal_re]
  rw [plugin, Complex.sq_norm, Complex.normSq_apply]
  simp [hz.1, hz.2, sq]

/-- One scalar projection. The first two trig means need only agree across rows
at this frequency. Pairwise independence suffices. -/
theorem expectations [IsProbabilityMeasure μ] (X : Ω → Fin B → ℝ) (hb : 2 ≤ B)
    (hx : ∀ i, Measurable (fun ω => X ω i))
    (hi : ∀ i j, i ≠ j → IndepFun (fun ω => X ω i) (fun ω => X ω j) μ)
    (t c s : ℝ) (hc : ∀ i, (∫ ω, cos (t * X ω i) ∂μ) = c)
    (hs : ∀ i, (∫ ω, sin (t * X ω i) ∂μ) = s) :
    let d := ((c - phi t) ^ 2 + s ^ 2) * phi t
    Integrable (fun ω => raw (X ω) t) μ ∧ Integrable (fun ω => plugin (X ω) t) μ ∧
    (∫ ω, u2 (X ω) t ∂μ) = c ^ 2 + s ^ 2 ∧
    (∫ ω, raw (X ω) t ∂μ) = d ∧
    (∫ ω, plugin (X ω) t ∂μ) = B * d + (1 - (c ^ 2 + s ^ 2)) * phi t := by
  intro d
  have hB : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  have b0 : (B : ℝ) ≠ 0 := by linarith
  have b1 : (B : ℝ) - 1 ≠ 0 := by linarith
  have ic (i) : Integrable (fun ω => cos (t * X ω i)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop)
      (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact abs_cos_le_one _)
  have ip (i j) : Integrable (fun ω => cos (t * X ω i - t * X ω j)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop)
      (Filter.Eventually.of_forall fun _ => by rw [Real.norm_eq_abs]; exact abs_cos_le_one _)
  have pair (i j) (hij : i ≠ j) :
      (∫ ω, cos (t * X ω i - t * X ω j) ∂μ) = c ^ 2 + s ^ 2 := by
    have aux (f : ℝ → ℝ) (hf : Measurable f) (bound : ∀ r, |f r| ≤ 1) :
        Integrable (fun ω => f (t * X ω i) * f (t * X ω j)) μ ∧
        (∫ ω, f (t * X ω i) * f (t * X ω j) ∂μ) =
          (∫ ω, f (t * X ω i) ∂μ) * ∫ ω, f (t * X ω j) ∂μ := by
      have hf' : Measurable (fun x : ℝ => f (t * x)) := by fun_prop
      refine ⟨(integrable_const (1 : ℝ)).mono' (by fun_prop) ?_,
        ((hi i j hij).comp hf' hf').integral_fun_mul_eq_mul_integral
          (hf'.comp (hx i)).aestronglyMeasurable (hf'.comp (hx j)).aestronglyMeasurable⟩
      exact Filter.Eventually.of_forall fun _ => by
        rw [Real.norm_eq_abs, abs_mul]
        exact (mul_le_of_le_one_left (abs_nonneg _) (bound _)).trans (bound _)
    have a := aux cos measurable_cos abs_cos_le_one
    have b := aux sin measurable_sin abs_sin_le_one
    simp_rw [cos_sub]
    rw [integral_add a.1 b.1, a.2, b.2, hc, hc, hs, hs, sq, sq]
  have iu : Integrable (fun ω => u2 (X ω) t) μ := by
    simp_rw [u2_pairs _ _ hb]
    exact (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => ip i j).div_const _
  have eu : (∫ ω, u2 (X ω) t ∂μ) = c ^ 2 + s ^ 2 := by
    simp_rw [u2_pairs _ _ hb]
    exact pair_mean (fun ω i j => cos (t * X ω i - t * X ω j)) hb _ ip pair
  have ir : Integrable (fun ω => re (X ω) t) μ :=
    (integrable_finsetSum _ fun i _ => ic i).div_const _
  have er : (∫ ω, re (X ω) t ∂μ) = c := by
    unfold re
    rw [integral_div, integral_finsetSum _ fun i _ => ic i]
    simp [hc, b0]

  have il := (ir.const_mul 2).mul_const (phi t)
  have iu' : Integrable (fun ω => u2 (X ω) t - 2 * re (X ω) t * phi t) μ := iu.sub il
  have ia : Integrable (fun ω => raw (X ω) t) μ :=
    (iu'.fun_add (integrable_const _)).mul_const _
  have ea : (∫ ω, raw (X ω) t ∂μ) = d := by
    unfold raw d
    rw [integral_mul_const, integral_add iu' (integrable_const _),
      integral_sub iu il, integral_mul_const, integral_const_mul, er, eu]
    simp
    left
    ring
  have expand (x : Fin B → ℝ) :
      plugin x t = (B - 1 : ℝ) * raw x t +
        (1 - 2 * re x t * phi t + phi t ^ 2) * phi t := by
    unfold plugin raw u2
    field_simp
    ring
  have ic' : Integrable (fun ω => 1 - 2 * re (X ω) t * phi t) μ := (integrable_const _).sub il
  have ie := (ic'.fun_add (integrable_const (phi t ^ 2))).mul_const (phi t)
  refine ⟨ia, ?_, eu, ea, ?_⟩
  · simp_rw [expand]
    exact (ia.const_mul _).fun_add ie
  simp_rw [expand]
  rw [integral_add (ia.const_mul _) ie,
    integral_const_mul, ea, integral_mul_const, integral_add ic' (integrable_const _),
    integral_sub (integrable_const _) il, integral_mul_const, integral_const_mul, er]
  simp [d]
  ring

/-- Applies to the entire per-view average, after weighting, before log. -/
theorem clipping {F : Ω → ℝ} (hi : Integrable F μ) :
    (∫ ω, max (F ω) 0 ∂μ) = (∫ ω, F ω ∂μ) + (∫ ω, max (-F ω) 0 ∂μ) ∧
    ((∫ ω, max (F ω) 0 ∂μ) = (∫ ω, F ω ∂μ) ↔ ∀ᵐ ω ∂μ, 0 ≤ F ω) := by
  have hn : Integrable (fun ω => max (-F ω) 0) μ := hi.neg.pos_part
  have e : (∫ ω, max (F ω) 0 ∂μ) = (∫ ω, F ω ∂μ) + ∫ ω, max (-F ω) 0 ∂μ := by
    rw [← integral_add hi hn]
    exact integral_congr_ae (Filter.Eventually.of_forall fun _ => by simp only [max_def]; split_ifs <;> linarith)
  refine ⟨e, ?_⟩
  rw [e, add_eq_left, integral_eq_zero_iff_of_nonneg_ae (f := fun ω => max (-F ω) 0)
    (Filter.Eventually.of_forall fun _ => le_max_right _ _) hn]
  simp [Filter.EventuallyEq]

/-- The tensor of half-range weights produced by ep_quadrature. -/
theorem weights (F : ℝ → ℝ) (h : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    (∑ k ∈ range (n + 1), F (k * h) *
      ((if k = 0 ∨ k = n then h / 2 else h) * phi (k * h))) =
      half (fun t => F t * phi t) h n := by
  rw [sum_range_succ, ← sum_range_add_sum_Ico _ hn]
  have interior (k : ℕ) (hk : k ∈ Ico 1 n) :
      F (k * h) * ((if k = 0 ∨ k = n then h / 2 else h) * phi (k * h)) =
      h * (F (k * h) * phi (k * h)) := by
    rw [ite_eq_right (by obtain ⟨_, _⟩ := mem_Ico.mp hk; omega)]
    ring
  rw [sum_congr rfl interior, ← mul_sum]
  simp [half]
  ring

/-- Fixed finite grid and direction average, linear even for dependent slices. -/
def estimate (F : Fin M → ℝ → ℝ) (h : ℝ) (n : ℕ) :=
  (∑ m, half (F m) h n) / M

theorem estimate_mean (F : Ω → Fin M → ℝ → ℝ) (h : ℝ) (n : ℕ)
    (hi : ∀ m t, Integrable (fun ω => F ω m t) μ) :
    Integrable (fun ω => estimate (F ω) h n) μ ∧
    (∫ ω, estimate (F ω) h n ∂μ) = estimate (fun m t => ∫ ω, F ω m t ∂μ) h n := by
  have ir (m) := integrable_finsetSum (Ico 1 n) fun k _ => hi m (k * h)
  have ie (m) := ((hi m 0).fun_add (hi m (n * h))).div_const (2 : ℝ)
  have im (m) (_ : m ∈ univ) := ((ie m).fun_add (ir m)).const_mul h
  refine ⟨(integrable_finsetSum _ im).div_const _, ?_⟩
  unfold estimate half
  rw [integral_div, integral_finsetSum _ im]
  congr 1
  refine sum_congr rfl fun m _ => ?_
  rw [integral_const_mul, integral_add (ie m) (ir m), integral_div,
    integral_add (hi m 0) (hi m (n * h)), integral_finsetSum (Ico 1 n) fun k _ => hi m (k * h)]

end SIGReg
end StableSSL
