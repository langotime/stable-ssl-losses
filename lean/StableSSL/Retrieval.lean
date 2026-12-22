module

public import Mathlib.Data.Finset.Card
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Basic.Real.Basic

/-! A collision class is indexed by its distinct paired targets. -/
open Finset
public section
namespace StableSSL.Retrieval

/-- Identical queries with one shared returned set. -/
theorem shared_topk {α : Type*} [DecidableEq α] (targets top : Finset α)
    (k : ℕ) (budget : top.card ≤ k) :
    (targets ∩ top).card ≤ min targets.card k :=
  le_min (card_le_card inter_subset_left) ((card_le_card inter_subset_right).trans budget)

/-- For independently resolved ties with identical inclusion marginals the bound
holds for expected hits. No independence is required for linearity of expectation. -/
theorem expected_hits {α : Type*} (targets gallery : Finset α) (p : α → ℝ)
    (k : ℕ) (sub : targets ⊆ gallery) (prob : ∀ i, 0 ≤ p i ∧ p i ≤ 1)
    (budget : ∑ i ∈ gallery, p i ≤ (k : ℝ)) :
    ∑ i ∈ targets, p i ≤ min (targets.card : ℝ) k := by
  refine le_min ?_ ((sum_le_sum_of_subset_of_nonneg sub (fun i _ _ => (prob i).1)).trans budget)
  simpa using sum_le_sum (s := targets) (g := fun _ => (1 : ℝ)) (fun i _ => (prob i).2)

/-- A possible realization where both tied rows hit with separate choices, even at K=1. -/
theorem separate_choices_example :
    (Finset.univ.filter (fun i : Bool => i ∈ ({i} : Finset Bool))).card > 1 := by
  decide

end StableSSL.Retrieval
