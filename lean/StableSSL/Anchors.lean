module

public import StableSSL.Common
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Selecting a fixed anchor subset. Only first and second moments need symmetry. -/
open Finset MeasureTheory

@[expose] public noncomputable section

namespace StableSSL.Anchors

variable {V B D : ℕ} (G : Finset (Fin V))

def avg (f : Fin V → ℝ) := (∑ v ∈ G, f v) / G.card

/-- The shared raw coherence is the average of the single-anchor scores.
No independence is required, even across objects. -/
theorem coherence_avg (hg : G.Nonempty) (z : Fin B → Fin V → Fin D → ℝ) :
    coherence G z = avg G (fun v => coherence {v} z) := by
  have h := card_pos.mpr hg
  simp only [coherence, avg, card_singleton, Nat.cast_one, mul_one, sum_singleton,
    ← sum_div, sum_add_distrib, sum_const, nsmul_eq_mul]
  rw [sum_comm (s := G) (t := univ)]
  simp only [div_eq_mul_inv, mul_inv_rev]
  field_simp

theorem avg_slope {f : Fin V → ℝ → ℝ} {t : ℝ} {h : Fin V → ℝ}
    (hf : ∀ i, HasDerivAt (f i) (h i) t) :
    HasDerivAt (fun r => avg G (fun i => f i r)) (avg G h) t :=
  (HasDerivAt.fun_sum fun i _ => hf i).div_const _

/-- Joint permutation invariance of a pair moment gives precisely two values. -/
theorem symmetric_pairs (k : Fin V → Fin V → ℝ)
    (hs : ∀ (σ : Equiv.Perm (Fin V)) i j, k (σ i) (σ j) = k i j)
    (u v : Fin V) (h : u ≠ v) (i j : Fin V) :
    k i j = if i = j then k u u else k u v := by
  rw [← hs (Equiv.swap i u) i j, Equiv.swap_apply_left]
  split
  · subst j; rw [Equiv.swap_apply_left]
  · rename_i hij
    let t := Equiv.swap i u j
    have ht : u ≠ t := by
      simpa [t] using (Equiv.swap i u).injective.ne hij
    rw [← hs (Equiv.swap t v) u t, Equiv.swap_apply_of_ne_of_ne ht h,
      Equiv.swap_apply_left]

section Moments

variable {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)

theorem exchangeable_mean (hg : G.Nonempty) (X : Fin V → Ω → ℝ)
    (hi : ∀ i, Integrable (X i) μ) (m : ℝ) (hm : ∀ i, (∫ ω, X i ω ∂μ) = m) :
    (∫ ω, avg G (fun i => X i ω) ∂μ) = m := by
  unfold avg
  rw [integral_div, integral_finsetSum G (fun i _ => hi i)]
  simp only [hm, sum_const, nsmul_eq_mul]
  exact mul_div_cancel_left₀ _ (by exact_mod_cast (card_pos.mpr hg).ne')

/-- A scalar centered score or an inner product of two whole gradient tensors.
The expected pair contribution has one diagonal and one off-diagonal value. -/
theorem pair_mean (hg : G.Nonempty) (K : Fin V → Fin V → Ω → ℝ)
    (hi : ∀ i j, Integrable (K i j) μ) (a b : ℝ)
    (hk : ∀ i j, (∫ ω, K i j ω ∂μ) = if i = j then a else b) :
    (∫ ω, (∑ i ∈ G, ∑ j ∈ G, K i j ω) / (G.card : ℝ)^2 ∂μ) =
      b + (a-b) / G.card := by
  have h := card_pos.mpr hg
  have row (i) (hi : i ∈ G) :
      (∑ j ∈ G, if i = j then a else b) = (G.card : ℝ)*b + (a-b) := by
    simp_rw [show ∀ j, (if i = j then a else b) = b + (if i = j then a-b else 0)
      from fun j => by split <;> ring]
    simp [sum_add_distrib, hi]
  rw [integral_div, integral_finsetSum G (fun i _ => integrable_finsetSum G (fun j _ => hi i j))]
  simp_rw [integral_finsetSum G (fun j _ => hi _ j), hk]
  rw [sum_congr rfl row, sum_const, nsmul_eq_mul]
  field_simp

theorem exchangeable_variance (hg : G.Nonempty) (X : Fin V → Ω → ℝ) (m a b : ℝ)
    (hi : ∀ i j, Integrable (fun ω => (X i ω - m) * (X j ω - m)) μ)
    (hk : ∀ i j, (∫ ω, (X i ω - m) * (X j ω - m) ∂μ) = if i = j then a else b) :
    (∫ ω, (avg G (fun i => X i ω) - m)^2 ∂μ) = b + (a-b) / G.card := by
  have h := card_pos.mpr hg
  refine Eq.trans ?_ (pair_mean G μ hg _ hi a b hk)
  congr 1
  funext ω
  simp only [avg, ← mul_sum, ← sum_mul, sum_sub_distrib, sum_const, nsmul_eq_mul]
  field_simp

/-- Permuting gradient coordinates together leaves the dot product invariant.
Individual coordinates need not have the same distribution. -/
theorem gradient_energy {ι : Type} [Fintype ι] (hg : G.Nonempty)
    (H : Fin V → Ω → ι → ℝ) (a b : ℝ)
    (hi : ∀ i j, Integrable (fun ω => H i ω ⬝ᵥ H j ω) μ)
    (hk : ∀ i j, (∫ ω, H i ω ⬝ᵥ H j ω ∂μ) = if i = j then a else b) :
    let F := fun ω => (G.card : ℝ)⁻¹ • ∑ i ∈ G, H i ω
    (∫ ω, F ω ⬝ᵥ F ω ∂μ) = b + (a-b) / G.card := by
  dsimp only
  refine Eq.trans ?_ (pair_mean G μ hg _ hi a b hk)
  congr 1
  funext ω
  rw [smul_dotProduct, dotProduct_smul, sum_dotProduct]
  simp only [smul_eq_mul, dotProduct_sum]
  ring

/-- For diagonal and cross moments of two equal-energy vectors, b ≤ a. -/
theorem cross_le_self {ι : Type} [Fintype ι] (x y : Ω → ι → ℝ)
    (hx : Integrable (fun ω => x ω ⬝ᵥ x ω) μ)
    (hy : Integrable (fun ω => y ω ⬝ᵥ y ω) μ)
    (hxy : Integrable (fun ω => x ω ⬝ᵥ y ω) μ)
    (he : (∫ ω, x ω ⬝ᵥ x ω ∂μ) = ∫ ω, y ω ⬝ᵥ y ω ∂μ) :
    (∫ ω, x ω ⬝ᵥ y ω ∂μ) ≤ ∫ ω, x ω ⬝ᵥ x ω ∂μ := by
  have h : (∫ ω, x ω ⬝ᵥ y ω + x ω ⬝ᵥ y ω ∂μ) ≤
      ∫ ω, x ω ⬝ᵥ x ω + y ω ⬝ᵥ y ω ∂μ := by
    refine integral_mono (hxy.add hxy) (hx.add hy) fun ω => ?_
    dsimp only
    unfold dotProduct
    rw [← sum_add_distrib, ← sum_add_distrib]
    exact sum_le_sum fun i _ => by nlinarith [sq_nonneg (x ω i - y ω i)]
  rw [integral_add hxy hxy, integral_add hx hy, he] at h
  linarith

end Moments

theorem gap (hg : G.Nonempty) {a b : ℝ} (hab : b ≤ a) :
    0 ≤ (b + (a-b) / G.card) - (b + (a-b) / V) := by
  have h := card_pos.mpr hg
  have le : (G.card : ℝ) ≤ V := by exact_mod_cast (card_finset_fin_le G)
  exact sub_nonneg.mpr (add_le_add_right (div_le_div_of_nonneg_left
    (sub_nonneg.mpr hab) (by positivity) le) _)

/-- A fixed subset needs only common single-anchor expectations. -/
theorem coherence_mean {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (hg : G.Nonempty) (Z : Ω → Fin B → Fin V → Fin D → ℝ)
    (hi : ∀ v, Integrable (fun ω => coherence {v} (Z ω)) μ)
    (hs : ∀ (σ : Equiv.Perm (Fin V)) v, (∫ ω, coherence {σ v} (Z ω) ∂μ) =
      ∫ ω, coherence {v} (Z ω) ∂μ) :
    (∫ ω, coherence G (Z ω) ∂μ) = ∫ ω, coherence univ (Z ω) ∂μ := by
  obtain ⟨v, hv⟩ := hg
  have h (S : Finset (Fin V)) (hne : S.Nonempty) :
      (∫ ω, coherence S (Z ω) ∂μ) = ∫ ω, coherence {v} (Z ω) ∂μ := by
    simp_rw [coherence_avg S hne]
    exact exchangeable_mean S μ hne _ hi _ (fun i => by simpa using hs (Equiv.swap v i) v)
  exact (h G ⟨v, hv⟩).trans (h univ ⟨v, mem_univ _⟩).symm

/-- The derivative of the difference between the two centroids. -/
def coeff (i : Fin V) := (if i ∈ G then 1 / (G.card : ℝ) else 0) - 1 / (V : ℝ)

theorem coeff_sum (x : Fin V → ℝ) :
    ∑ i, coeff G i * x i = avg G x - avg univ x := by
  simp only [coeff, sub_mul, ite_mul, zero_mul, sum_sub_distrib, ← sum_filter, filter_mem_eq_inter,
    univ_inter, ← mul_sum, avg, card_univ, Fintype.card_fin, div_eq_inv_mul, mul_one]

/-- One object and one coordinate, before the outer mean over objects and coordinates. -/
def mseGrad (x : Fin V → ℝ) (i : Fin V) :=
  2 / V * (x i - avg univ x) + 2 * (avg G x - avg univ x) * coeff G i

theorem mse_slope (x : Fin V → ℝ → ℝ) {t : ℝ} {h : Fin V → ℝ} (hv : 0 < V) (hg : G.Nonempty)
    (hx : ∀ i, HasDerivAt (x i) (h i) t) :
    HasDerivAt (fun r => (∑ i, (x i r - avg G (fun j => x j r))^2) / V)
      (∑ i, mseGrad G (fun j => x j t) i * h i) t := by
  have hG := card_pos.mpr hg
  have he (i) := ((hx i).sub (avg_slope G hx)).fun_pow 2
  convert (HasDerivAt.fun_sum (u := univ) fun i _ => he i).div_const (V : ℝ) using 1
  simp only [mseGrad, add_mul, mul_assoc, sum_add_distrib, ← mul_sum, coeff_sum]
  simp only [avg, card_univ, Fintype.card_fin, Nat.cast_ofNat, Nat.reduceSub, pow_one,
    Pi.sub_apply, mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, ← mul_sum, sum_const,
    nsmul_eq_mul]
  field_simp
  ring

theorem mse_gradient_energy (x : Fin V → ℝ) (hg : G.Nonempty) (hv : 0 < V) :
    (∑ i, mseGrad G x i ^ 2) = (∑ i, mseGrad univ x i ^ 2) +
      4 * (1 / (G.card : ℝ) + 1 / (V : ℝ)) * (avg G x - avg univ x)^2 := by
  have h := card_pos.mpr hg
  have zero : ∑ i, coeff G i = 0 := by
    have e := coeff_sum G (fun _ => 1)
    simp [avg, h.ne', hv.ne'] at e
    exact e
  have sqc : ∑ i, coeff G i ^ 2 = 1 / (G.card : ℝ) - 1 / (V : ℝ) := by
    simp_rw [sq]
    rw [coeff_sum, avg, avg, zero]
    simp [coeff, sum_sub_distrib, h.ne']
    field_simp
  have cross : ∑ i, (x i - avg univ x) * coeff G i = avg G x - avg univ x := by
    simp_rw [mul_comm _ (coeff G _), mul_sub, sum_sub_distrib, ← sum_mul, coeff_sum, zero]
    ring
  simp only [mseGrad, sub_self, mul_zero, zero_mul, add_zero, add_sq, mul_pow,
    mul_assoc, sum_add_distrib, ← mul_sum, sqc]
  simp only [mul_left_comm (x _ - avg univ x) 2,
    mul_left_comm (x _ - avg univ x) (avg G x - avg univ x), ← mul_sum, cross]
  ring

end StableSSL.Anchors
