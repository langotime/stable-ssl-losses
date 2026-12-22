module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! One InfoNCE row. Logits already include division by the positive temperature. -/
open Finset Real

@[expose] public noncomputable section

namespace StableSSL.InfoNCE

variable {V B : ℕ} (a : Fin V × Fin B) (s : Fin V × Fin B → ℝ)

/-- Mask the diagonal before normalizing, keeping positives in the denominator. -/
def positives := (univ.erase a).filter fun j => j.2 = a.2

theorem positive_count : (positives a).card = V - 1 := by
  have h : positives a = (univ.erase a.1).image (fun v => (v, a.2)) := by
    ext ⟨v, b⟩
    simp [positives, Prod.ext_iff]
    grind
  rw [h, card_image_of_injective _ (fun _ _ h => congrArg Prod.fst h)]
  simp [card_erase_of_mem]

def partition := ∑ j ∈ univ.erase a, exp (s j)

def row : ℝ :=
  (∑ p ∈ positives a, -log (exp (s p) / partition a s)) / (V - 1 : ℝ)

theorem partition_pos (hV : 2 ≤ V) : 0 < partition a s := by
  have hp : (positives a).Nonempty := card_pos.mp (by rw [positive_count]; omega)
  exact sum_pos (fun _ _ => exp_pos _) (hp.mono (filter_subset _ _))

/-- Mean negative log probability equals log-sum-exp minus mean positive logit. -/
theorem row_eq (hV : 2 ≤ V) :
    row a s = log (partition a s) - (∑ p ∈ positives a, s p) / (V - 1 : ℝ) := by
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  unfold row
  simp_rw [log_div (exp_ne_zero _) (partition_pos a s hV).ne', log_exp, neg_sub,
    sum_sub_distrib, sum_const, positive_count, nsmul_eq_mul,
    Nat.cast_sub (show 1 ≤ V by omega), Nat.cast_one]
  field_simp

/-- Softmax probability for any non-self candidate. -/
def weight (j : Fin V × Fin B) := exp (s j) / partition a s

/-- Only the V-1 positives have target mass. -/
def uniformKL (w : Fin V × Fin B → ℝ) : ℝ :=
  let q := 1 / (V - 1 : ℝ)
  ∑ p ∈ positives a, q * log (q / w p)

theorem row_excess_eq_kl (hV : 2 ≤ V) :
    row a s - log (V - 1 : ℝ) = uniformKL a (weight a s) := by
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  have hp := partition_pos a s hV
  unfold uniformKL weight row
  simp only [one_div, log_div (inv_ne_zero (sub_pos.mpr hv).ne')
    (div_ne_zero (exp_ne_zero _) hp.ne'), log_inv, ← mul_sum, sum_sub_distrib,
    sum_const, positive_count, nsmul_eq_mul, sum_neg_distrib,
    Nat.cast_sub (show 1 ≤ V by omega), Nat.cast_one]
  field_simp
  ring

/-- Python subtracts the target entropy once, after averaging over anchors. -/
theorem excess_eq_mean_kl (scores : Fin V × Fin B → Fin V × Fin B → ℝ)
    (hV : 2 ≤ V) (hB : 0 < B) :
    (∑ i, row i (scores i)) / (V * B : ℝ) - log (V - 1 : ℝ) =
      (∑ i, uniformKL i (weight i (scores i))) / (V * B : ℝ) := by
  simp_rw [← row_excess_eq_kl _ _ hV, sum_sub_distrib, sum_const, card_univ,
    Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul, Nat.cast_mul]
  rw [sub_div, mul_div_cancel_left₀ _ (by positivity : (V * B : ℝ) ≠ 0)]

def positiveMass := ∑ p ∈ positives a, weight a s p

theorem mass_bounds (hV : 2 ≤ V) : 0 < positiveMass a s ∧ positiveMass a s ≤ 1 := by
  have hw (p) : 0 < weight a s p := div_pos (exp_pos _) (partition_pos a s hV)
  constructor
  · exact sum_pos (fun p _ => hw p) (card_pos.mp (by rw [positive_count]; omega))
  · calc
      _ ≤ ∑ p ∈ univ.erase a, weight a s p :=
        sum_le_sum_of_subset_of_nonneg (filter_subset _ _) (fun p _ _ => (hw p).le)
      _ = 1 := by
        unfold weight
        simp only [div_eq_mul_inv, ← sum_mul]
        exact mul_inv_cancel₀ (partition_pos a s hV).ne'

def imbalance := uniformKL a (fun p => weight a s p / positiveMass a s)

/-- Conditioning on the positives separates missing mass from within-positive imbalance. -/
theorem split_kl (hV : 2 ≤ V) :
    uniformKL a (weight a s) = -log (positiveMass a s) + imbalance a s := by
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  have hw (p) : 0 < weight a s p := div_pos (exp_pos _) (partition_pos a s hV)
  have hm := (mass_bounds a s hV).1
  have h (p) : log (1 / (V - 1 : ℝ) / (weight a s p / positiveMass a s)) =
      log (1 / (V - 1 : ℝ) / weight a s p) + log (positiveMass a s) := by
    have hwp := hw p
    rw [← log_mul (by positivity) hm.ne']
    congr 1
    field_simp
  unfold imbalance uniformKL
  simp only [h, ← mul_sum, sum_add_distrib, sum_const, positive_count, nsmul_eq_mul,
    Nat.cast_sub (show 1 ≤ V by omega), Nat.cast_one]
  field_simp
  ring

theorem excess_split (scores : Fin V × Fin B → Fin V × Fin B → ℝ)
    (hV : 2 ≤ V) (hB : 0 < B) :
    (∑ i, row i (scores i)) / (V * B : ℝ) - log (V - 1 : ℝ) =
      (∑ i, -log (positiveMass i (scores i))) / (V * B : ℝ) +
      (∑ i, imbalance i (scores i)) / (V * B : ℝ) := by
  simp_rw [excess_eq_mean_kl scores hV hB, split_kl _ _ hV, sum_add_distrib, add_div]

theorem two_view_imbalance (i : Fin 2 × Fin B) (scores : Fin 2 × Fin B → ℝ) :
    imbalance i scores = 0 := by
  obtain ⟨p, hp⟩ := card_eq_one.mp (positive_count i)
  have hw : 0 < weight i scores p := div_pos (exp_pos _) (partition_pos i scores (by decide))
  norm_num [imbalance, uniformKL, positiveMass, hp, hw.ne']

/-- Even perfect separation cannot drive the multi-positive loss below log(V-1). -/
theorem row_lower_bound (hV : 2 ≤ V) : log (V - 1 : ℝ) ≤ row a s := by
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  let m := (∑ p ∈ positives a, s p) / (V - 1 : ℝ)
  have h : (V - 1 : ℝ) * exp m ≤ partition a s := by
    calc
      _ = ∑ p ∈ positives a, (s p - m + 1) * exp m := by
        rw [← sum_mul, sum_add_distrib, sum_sub_distrib, sum_const, sum_const,
          positive_count, nsmul_eq_mul, nsmul_eq_mul, Nat.cast_sub (show 1 ≤ V by omega),
          Nat.cast_one, mul_one]
        unfold m
        field_simp
        ring
      _ ≤ ∑ p ∈ positives a, exp (s p) := by
        refine sum_le_sum fun p _ => ?_
        exact (mul_le_mul_of_nonneg_right (add_one_le_exp (s p - m)) (exp_pos m).le).trans_eq
          (by rw [← exp_add, sub_add_cancel])
      _ ≤ partition a s := sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
        (fun _ _ _ => (exp_pos _).le)
  rw [row_eq a s hV, le_sub_iff_add_le]
  have hl := log_le_log (by positivity) h
  rwa [log_mul (by positivity) (exp_pos m).ne', log_exp] at hl

/-- Uniform logits give the log of the number of non-self candidates. -/
theorem uniform_row (hV : 2 ≤ V) (c : ℝ) :
    row a (fun _ => c) = log ((V : ℝ) * B - 1) := by
  have hv : 1 < (V : ℝ) := by exact_mod_cast (show 1 < V by omega)
  have hb : 0 < B := Nat.zero_lt_of_lt a.2.isLt
  have hn : 1 ≤ V * B := Nat.mul_pos (by omega) hb
  have hz : 0 < (V : ℝ) * B - 1 := by
    have h : (1 : ℝ) ≤ B := by exact_mod_cast hb
    nlinarith
  rw [row_eq a _ hV]
  simp only [partition, sum_const, card_erase_of_mem (mem_univ _), card_univ,
    Fintype.card_prod, Fintype.card_fin, positive_count, nsmul_eq_mul,
    Nat.cast_sub hn, Nat.cast_sub (show 1 ≤ V by omega), Nat.cast_mul, Nat.cast_one]
  rw [log_mul hz.ne' (exp_ne_zero _), log_exp, mul_div_cancel_left₀ _ (by linarith : (V : ℝ) - 1 ≠ 0)]
  ring

end StableSSL.InfoNCE
