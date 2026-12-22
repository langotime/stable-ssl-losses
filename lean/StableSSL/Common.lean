module

public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Shared matrix identities and view alignment in losses/_common.py. -/
open Finset Matrix

@[expose] public section

namespace StableSSL

variable {V B D : ℕ}

noncomputable def frobSq (A : Matrix (Fin B) (Fin D) ℝ) : ℝ :=
  ∑ i, ∑ j, A i j ^ 2

theorem frobSq_smul (r : ℝ) (A : Matrix (Fin B) (Fin D) ℝ) :
    frobSq (r • A) = r ^ 2 * frobSq A := by
  simp [frobSq, mul_pow, Finset.mul_sum]

theorem frobSq_trace (A : Matrix (Fin B) (Fin D) ℝ) :
    frobSq A = trace (A * Aᵀ) := by
  simp [frobSq, trace, Matrix.mul_apply, sq]

/-- The smaller Gram matrix can be used on either side of a rectangular matrix. -/
theorem gram_frobSq (U : Matrix (Fin B) (Fin D) ℝ) :
    frobSq (U * Uᵀ) = frobSq (Uᵀ * U) := by
  rw [frobSq_trace, frobSq_trace, transpose_mul, transpose_mul, transpose_transpose,
    ← Matrix.mul_assoc, trace_mul_cycle]
  simp only [Matrix.mul_assoc]

/-- One coordinate of mse_view_invariance. The anchor can be the mean of any
nonempty group of views. A subset adds a squared offset to the all-view variance. -/
theorem mse_anchor (x : Fin V → ℝ) (a : ℝ) (hV : 0 < V) :
    let m := (∑ v, x v) / V
    (∑ v, (x v - a) ^ 2) / V = (∑ v, (x v - m) ^ 2) / V + (m - a) ^ 2 := by
  dsimp only
  have expand (b : ℝ) : (∑ v, (x v - b) ^ 2) =
      (∑ v, x v ^ 2) - 2 * (∑ v, x v) * b + V * b ^ 2 := by
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum,
      sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [expand, expand]
  field_simp
  ring

/-- Remove precisely the self-pairs of the selected anchors. -/
theorem sum_excluding_self (G : Finset (Fin V)) (f : Fin V → Fin V → ℝ) :
    (∑ u ∈ G, ∑ v ∈ univ.erase u, f u v) =
      (∑ u ∈ G, ∑ v, f u v) - ∑ u ∈ G, f u u := by
  simp_rw [sum_erase_eq_sub (mem_univ _), sum_sub_distrib]

/-- Per object, the first n_global views are a special case of any anchor set G.
The diagonal uses actual squared lengths, including for rows below epsilon. -/
theorem coherence_sum (G : Finset (Fin V)) (z : Fin V → Fin D → ℝ) :
    (∑ u ∈ G, ∑ v ∈ univ.erase u, z v ⬝ᵥ z u) =
      (∑ v, z v) ⬝ᵥ (∑ u ∈ G, z u) - ∑ u ∈ G, z u ⬝ᵥ z u := by
  rw [sum_excluding_self G (fun u v => z v ⬝ᵥ z u), dotProduct_sum]
  simp_rw [sum_dotProduct]

theorem dot_sq_le_one {x y : Fin D → ℝ} (hx : x ⬝ᵥ x ≤ 1) (hy : y ⬝ᵥ y ≤ 1) :
    (x ⬝ᵥ y) ^ 2 ≤ 1 := by
  calc
    _ ≤ (x ⬝ᵥ x) * (y ⬝ᵥ y) := by
      simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ x y
    _ ≤ 1 * (y ⬝ᵥ y) := mul_le_mul_of_nonneg_right hx (sum_nonneg fun i _ => mul_self_nonneg (y i))
    _ ≤ 1 := by simpa using hy

/-- Raw batch coherence, before the positive floor used by the logarithm. -/
noncomputable def coherence (G : Finset (Fin V)) (z : Fin B → Fin V → Fin D → ℝ) : ℝ :=
  (1 + (∑ b, ∑ u ∈ G, ∑ v ∈ univ.erase u, z b v ⬝ᵥ z b u) /
    (B * G.card * ((V : ℝ) - 1))) / 2

theorem coherence_bounds (G : Finset (Fin V)) (z : Fin B → Fin V → Fin D → ℝ)
    (hB : 0 < B) (hV : 2 ≤ V) (hG : G.Nonempty)
    (hz : ∀ b v, z b v ⬝ᵥ z b v ≤ 1) :
    0 ≤ coherence G z ∧ coherence G z ≤ 1 := by
  have pair (b : Fin B) (v u : Fin V) : |z b v ⬝ᵥ z b u| ≤ 1 := by
    have hs := dot_sq_le_one (hz b v) (hz b u)
    exact abs_le.mpr ⟨by nlinarith, by nlinarith⟩
  have bound :
      |∑ b, ∑ u ∈ G, ∑ v ∈ univ.erase u, z b v ⬝ᵥ z b u| ≤
        B * G.card * ((V : ℝ) - 1) := by
    calc
      _ ≤ ∑ _b : Fin B, ∑ u ∈ G, ∑ _v ∈ univ.erase u, (1 : ℝ) := by
        apply (abs_sum_le_sum_abs _ _).trans
        refine sum_le_sum fun b _ => (abs_sum_le_sum_abs _ _).trans ?_
        refine sum_le_sum fun u _ => (abs_sum_le_sum_abs _ _).trans ?_
        exact sum_le_sum fun v _ => pair b v u
      _ = _ := by
        simp [card_erase_of_mem, Nat.cast_sub (show 1 ≤ V by omega), mul_assoc, mul_sub]
  have hcard := card_pos.mpr hG
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  have hd : 0 < B * G.card * ((V : ℝ) - 1) := by positivity
  have hm :
      |(∑ b, ∑ u ∈ G, ∑ v ∈ univ.erase u, z b v ⬝ᵥ z b u) /
        (B * G.card * ((V : ℝ) - 1))| ≤ 1 := by
    rw [abs_div, abs_of_pos hd]
    exact (div_le_one hd).mpr bound
  unfold coherence
  constructor <;> linarith [abs_le.mp hm]

/-- Opposite unit views attain the lower bound, so a log needs a positive floor. -/
theorem coherence_antipodal (z : Fin B → Fin 2 → Fin D → ℝ) (hB : 0 < B)
    (opposite : ∀ b, z b 1 = -z b 0) (unit : ∀ b v, z b v ⬝ᵥ z b v = 1) :
    coherence univ z = 0 := by
  unfold coherence
  simp_rw [coherence_sum, unit]
  simp [Fin.sum_univ_two, opposite]
  rw [show (2 : ℝ) - 1 = 1 by linarith, mul_one, neg_div, div_self (by positivity), add_neg_cancel]

end StableSSL
