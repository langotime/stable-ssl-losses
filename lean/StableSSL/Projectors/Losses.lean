module

public import StableSSL.VISReg
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! Loss-side gradients versus the gradients reaching earlier layers. -/
open Matrix Finset
@[expose] public noncomputable section

namespace StableSSL.Projectors

variable {d D B : ℕ}

/-- Dot products of two backpropagated gradients use the output-side Gram. -/
theorem pulled_dot (J : Matrix (Fin D) (Fin d) ℝ) (g h : Fin D → ℝ) :
    (Jᵀ *ᵥ g) ⬝ᵥ (Jᵀ *ᵥ h) = g ⬝ᵥ (J * Jᵀ) *ᵥ h := by
  rw [← mulVec_mulVec, dotProduct_mulVec g, mulVec_transpose]

/-- The weighted agreement gradient is g, the other weighted terms sum to h.
A step along minus their sum is locally favorable iff this score is positive. -/
def agreementScore (g h : Fin d → ℝ) := 1 + (g ⬝ᵥ h) / (g ⬝ᵥ g)

theorem agreement_sign (g h : Fin d → ℝ) (hg : 0 < g ⬝ᵥ g) :
    g ⬝ᵥ (-(g + h)) < 0 ↔ 0 < agreementScore g h := by
  rw [dotProduct_neg, dotProduct_add, neg_lt_zero, agreementScore]
  field_simp
  rw [zero_mul]

/-- Sufficient sign-preservation test using a reference scalar gain on
the two measured gradients. Can be evaluated with matrix-vector products. -/
theorem stable_sign (J : Matrix (Fin D) (Fin d) ℝ) (g r : Fin D → ℝ) (c : ℝ)
    (hc : 0 < c) (hg : 0 < g ⬝ᵥ r)
    (err : let v := (J * Jᵀ) *ᵥ r - c • r
           (g ⬝ᵥ g) * (v ⬝ᵥ v) < (c * (g ⬝ᵥ r)) ^ 2) :
    0 < (Jᵀ *ᵥ g) ⬝ᵥ (Jᵀ *ᵥ r) := by
  rw [pulled_dot]
  let v := (J * Jᵀ) *ᵥ r - c • r
  have cs : (g ⬝ᵥ v)^2 ≤ (g ⬝ᵥ g) * (v ⬝ᵥ v) := by
    simpa only [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq univ g v
  have hl : -(c * (g ⬝ᵥ r)) < g ⬝ᵥ v := by
    nlinarith [cs.trans_lt err, mul_pos hc hg]
  unfold v at hl
  rw [dotProduct_sub, dotProduct_smul, smul_eq_mul] at hl
  linarith

theorem stable_agreement (J : Matrix (Fin D) (Fin d) ℝ) (g h : Fin D → ℝ) (c : ℝ)
    (hc : 0 < c) (hg : 0 < g ⬝ᵥ (g + h))
    (err : let v := (J * Jᵀ) *ᵥ (g + h) - c • (g + h)
           (g ⬝ᵥ g) * (v ⬝ᵥ v) < (c * (g ⬝ᵥ (g + h))) ^ 2) :
    0 < agreementScore (Jᵀ *ᵥ g) (Jᵀ *ᵥ h) := by
  have hp := stable_sign J g (g + h) c hc hg err
  rw [mulVec_add] at hp
  have hne : Jᵀ *ᵥ g ≠ 0 := by
    intro he
    rw [he, zero_dotProduct] at hp
    exact lt_irrefl _ hp
  have hn : 0 < (Jᵀ *ᵥ g) ⬝ᵥ (Jᵀ *ᵥ g) := by
    exact lt_of_le_of_ne (sum_nonneg fun i _ => mul_self_nonneg _)
      (Ne.symm (mt dotProduct_self_eq_zero.mp hne))
  rw [← agreement_sign _ _ hn, dotProduct_neg, neg_lt_zero]
  exact hp

/-- A diagonal head reverses the sign even though all directions survive. -/
theorem sign_flip :
    let g : Fin 2 → ℝ := ![1, 1]
    let h : Fin 2 → ℝ := ![2, -3/2]
    let J : Matrix (Fin 2) (Fin 2) ℝ := diagonal ![1, 3]
    0 < agreementScore g h ∧ agreementScore (Jᵀ *ᵥ g) (Jᵀ *ᵥ h) < 0 := by
  norm_num [agreementScore, dotProduct, Fin.sum_univ_two, mulVec, diagonal_apply]

/-- Unit rows (or norms at most one) cannot have total coordinate
variance D when D > 1. This also applies below a positive norm floor. -/
theorem unit_budget (X : Matrix (Fin B) (Fin D) ℝ) (hb : 0 < B)
    (h : ∀ i, ∑ j, X i j ^ 2 ≤ 1) :
    (∑ j, VISReg.variance X j) + ∑ j, Covariance.meanRow X j ^ 2 ≤ 1 := by
  rw [← sum_add_distrib]
  simp_rw [← VISReg.energy X _ hb]
  rw [← Finset.sum_div, sum_comm, div_le_iff₀ (by positivity : 0 < (B : ℝ))]
  simpa using sum_le_sum (s := univ) (fun i _ => h i)

theorem unit_variance_impossible (X : Matrix (Fin B) (Fin D) ℝ) (hb : 0 < B)
    (hd : 1 < D) (h : ∀ i, ∑ j, X i j ^ 2 ≤ 1) :
    ¬ ∀ j, VISReg.variance X j = 1 := by
  intro he
  have bound := unit_budget X hb h
  simp only [he, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at bound
  have hD : (1 : ℝ) < D := by exact_mod_cast hd
  linarith [sum_nonneg (s := univ) (fun j _ => sq_nonneg (Covariance.meanRow X j))]

end StableSSL.Projectors
