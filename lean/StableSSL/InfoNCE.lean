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

private theorem partition_pos (hV : 2 ≤ V) : 0 < partition a s := by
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
