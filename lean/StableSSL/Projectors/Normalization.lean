module

public import StableSSL.Gradients
public import StableSSL.Helmert
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A block is one example for LN/RMS or a training channel for BN. -/
open Matrix Real Finset
@[expose] public noncomputable section
namespace StableSSL.Projectors

variable {n : ℕ} {t : ℝ}

def removeMean (x : Fin n → ℝ) (i : Fin n) := x i - (∑ j, x j) / n

theorem removeMean_slope {x : ℝ → Fin n → ℝ} {u : Fin n → ℝ}
    (h : ∀ i, HasDerivAt (fun s => x s i) (u i) t) (i : Fin n) :
    HasDerivAt (fun s => removeMean (x s) i) (removeMean u i) t :=
  (h i).fun_sub ((HasDerivAt.fun_sum fun j _ => h j).div_const _)

/-- q=1/n for variance or mean square. q=1 and ε=0 for smooth unit scaling. -/
def scaleBlock (q ε : ℝ) (x : Fin n → ℝ) (i : Fin n) :=
  x i / √(q * (x ⬝ᵥ x) + ε)

def blockJ (q ε : ℝ) (x u : Fin n → ℝ) (i : Fin n) :=
  let r := √(q * (x ⬝ᵥ x) + ε)
  u i / r - x i * (q * (x ⬝ᵥ u)) / r^3

theorem block_slope {x : ℝ → Fin n → ℝ} {u : Fin n → ℝ} (q ε : ℝ)
    (h : ∀ i, HasDerivAt (fun s => x s i) (u i) t)
    (hp : 0 < q * (x t ⬝ᵥ x t) + ε) (i : Fin n) :
    HasDerivAt (fun s => scaleBlock q ε (x s) i) (blockJ q ε (x t) u i) t := by
  have d := (((dot_slope h h).const_mul q).add_const ε).sqrt hp.ne'
  have hr := Real.sqrt_pos.mpr hp
  have e := (h i).fun_div d hr.ne'
  unfold scaleBlock blockJ
  convert e using 1
  rw [dotProduct_comm u (x t)]
  field_simp
  ring

/-- Learned affine parameters are held fixed when differentiating inputs. -/
theorem affine_slope {x : ℝ → ℝ} {v : ℝ} (h : HasDerivAt x v t) (γ β : ℝ) :
    HasDerivAt (fun a => γ * x a + β) (γ * v) t :=
  (h.const_mul γ).add_const β

theorem tangent (q ε : ℝ) (x u : Fin n → ℝ) (hu : x ⬝ᵥ u = 0) (i : Fin n) :
    blockJ q ε x u i = u i / √(q * (x ⬝ᵥ x) + ε) := by simp [blockJ, hu]

theorem radial_block (q ε : ℝ) (x : Fin n → ℝ)
    (hp : 0 < q * (x ⬝ᵥ x) + ε) (i : Fin n) :
    blockJ q ε x x i = ε * x i / (√(q * (x ⬝ᵥ x) + ε)) ^ 3 := by
  unfold blockJ
  dsimp only
  have hr := Real.sqrt_pos.mpr hp
  field_simp
  nlinarith [congrArg (fun z => x i * z) (Real.sq_sqrt hp.le)]

theorem removeMean_add_const (x : Fin n → ℝ) (c : ℝ) :
    removeMean (fun i => x i + c) = removeMean x := by
  funext i
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr i.pos.ne'
  simp only [removeMean, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_eq_mul]
  field_simp
  ring

theorem singleton_ln (x : Fin 1 → ℝ) (q γ β ε : ℝ) (_he : 0 < ε) :
    γ * scaleBlock q ε (removeMean x) 0 + β = β := by
  simp [scaleBlock, removeMean]

theorem blockJ_zero (u : Fin n → ℝ) (q ε : ℝ) (i : Fin n) :
    blockJ q ε 0 u i = u i / √ε := by simp [blockJ]

/-- At a constant block, a perturbation of a different coordinate is
visible after centering. For BN these coordinates can be different objects. -/
theorem cross_entry (i j : Fin n) (h : i ≠ j) (q ε : ℝ) (_he : 0 < ε) :
    blockJ q ε 0 (removeMean (Pi.single j 1)) i = (-1 / n) / √ε := by
  simp [blockJ, removeMean, Pi.single_apply, h, div_eq_mul_inv]

theorem shift_killed (hn : 0 < n) (c : ℝ) :
    removeMean (fun _ : Fin n => c) = 0 := by
  have h : (n : ℝ) ≠ 0 := by positivity
  funext i
  simp [removeMean, ← Nat.cast_smul_eq_nsmul ℝ, h]

theorem radial_nonzero {q ε : ℝ} {x : Fin n → ℝ}
    (hp : 0 < q * (x ⬝ᵥ x) + ε) (he : 0 < ε) (i : Fin n) (hi : x i ≠ 0) :
    blockJ q ε x x i ≠ 0 := by
  rw [radial_block q ε x hp]
  exact div_ne_zero (mul_ne_zero he.ne' hi) (pow_ne_zero _ (Real.sqrt_pos.mpr hp).ne')

theorem centered_slope {x : ℝ → Fin n → ℝ} {u : Fin n → ℝ} (q γ β ε : ℝ)
    (h : ∀ i, HasDerivAt (fun s => x s i) (u i) t)
    (hp : 0 < q * (removeMean (x t) ⬝ᵥ removeMean (x t)) + ε) (i : Fin n) :
    HasDerivAt (fun s => γ * scaleBlock q ε (removeMean (x s)) i + β)
      (γ * blockJ q ε (removeMean (x t)) (removeMean u) i) t :=
  affine_slope (block_slope (x := fun s => removeMean (x s)) q ε (removeMean_slope h) hp i) γ β

theorem recenter (x : Fin n → ℝ) : removeMean (removeMean x) = removeMean x := by
  funext i
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr i.pos.ne'
  simp [removeMean, sum_sub_distrib, ← Nat.cast_smul_eq_nsmul ℝ, hn]
  field_simp
  ring

theorem centered_radial (x : Fin n → ℝ) (q ε : ℝ)
    (hp : 0 < q * (removeMean x ⬝ᵥ removeMean x) + ε) (i : Fin n) :
    blockJ q ε (removeMean x) (removeMean (removeMean x)) i =
      ε * removeMean x i / (√(q * (removeMean x ⬝ᵥ removeMean x) + ε)) ^ 3 := by
  rw [recenter, radial_block q ε _ hp]

theorem bn_cross_slope {x : ℝ → Fin n → ℝ} (i j : Fin n) (h : i ≠ j)
    (γ β ε : ℝ) (he : 0 < ε) (hz : removeMean (x t) = 0)
    (hu : ∀ k, HasDerivAt (fun s => x s k) ((Pi.single j 1 : Fin n → ℝ) k) t) :
    HasDerivAt (fun s => γ * scaleBlock (1 / n) ε (removeMean (x s)) i + β)
      (γ * ((-1 / n) / √ε)) t := by
  have hd := centered_slope (1 / n) γ β ε hu (by simp [hz, he]) i
  rwa [hz, cross_entry i j h _ _ he] at hd

/-- The cross-coordinate gain in a constant training channel is nonzero
unless the learned scale vanishes. -/
theorem coupled_bn (i j : Fin n) (h : i ≠ j) (q γ ε : ℝ) (he : 0 < ε) (hg : γ ≠ 0) :
    γ * blockJ q ε 0 (removeMean (Pi.single j 1)) i ≠ 0 := by
  have hn : 0 < n := i.pos
  rw [cross_entry i j h _ _ he]
  exact mul_ne_zero hg (div_ne_zero (div_ne_zero (by norm_num) (by positivity))
    (Real.sqrt_pos.mpr he).ne')

/-- A different object cannot change this output with frozen batch statistics.
The same independence holds when applying a function to each row separately. -/
theorem row_local {d : ℕ} (g : (Fin d → ℝ) → ℝ) (x : ℝ → Fin n → Fin d → ℝ)
    (i : Fin n) (hi : ∀ s, x s i = x t i) :
    HasDerivAt (fun s => g (x s i)) 0 t := by
  exact (hasDerivAt_const t (g (x t i))).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun s => congrArg g (hi s))

/-- Normalizing over features and then applying a fixed feature map cannot
restore the missing dimension. R can rescale rows, L can center the batch. -/
theorem layer_rank {b : ℕ} (X : Matrix (Fin b) (Fin (n+1)) ℝ)
    (L R : Matrix (Fin b) (Fin b) ℝ) (G : Matrix (Fin (n+1)) (Fin (n+1)) ℝ) :
    (L * R * (Covariance.center Xᵀ)ᵀ * G).rank ≤ n := by
  rw [← Covariance.helmert_center, transpose_mul]
  exact (rank_mul_le_left _ _).trans ((rank_mul_le_right _ _).trans
    ((rank_mul_le_left _ _).trans (Matrix.rank_le_width _)))

/-- Row centering after a learned bias removes that bias exactly. -/
theorem center_bias {d b : ℕ} (X : Matrix (Fin (b+1)) (Fin d) ℝ) (β : Fin d → ℝ) :
    Covariance.center (X + of fun _ j => β j) = Covariance.center X := by
  ext i j
  simp only [Covariance.center, Covariance.meanRow, of_apply, Matrix.add_apply,
    sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_eq_mul]
  have h : ((b+1 : ℕ) : ℝ) ≠ 0 := by positivity
  field_simp
  ring

/-- Centered rank bound on a complete final LN, including both affine parameters.
D is n+1. The row multipliers can include any inverse standard deviations. -/
theorem final_ln_rank {b : ℕ} (X : Matrix (Fin (b+1)) (Fin (n+1)) ℝ)
    (r : Fin (b+1) → ℝ) (γ β : Fin (n+1) → ℝ) :
    (Covariance.center (diagonal r * (Covariance.center Xᵀ)ᵀ * diagonal γ +
      of fun _ j => β j)).rank ≤ min b n := by
  rw [center_bias, ← Covariance.helmert_center]
  refine le_min ((rank_mul_le_left _ _).trans (Matrix.rank_le_width _)) ?_
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, ← Matrix.mul_assoc]
  exact layer_rank X _ _ _

end StableSSL.Projectors
