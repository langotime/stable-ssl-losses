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

/-- One LN row or one batch-stat BN channel. The latter uses constant γ
across the block. Both centering and scaling act on the whole block. -/
def normPull (ε : ℝ) (x γ u : Fin n → ℝ) : Fin n → ℝ :=
  removeMean (blockJ (1 / n) ε (removeMean x) (fun i => γ i * u i))

theorem mean_adjoint (u v : Fin n → ℝ) :
    u ⬝ᵥ removeMean v = removeMean u ⬝ᵥ v := by
  simp only [dotProduct, removeMean, mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, ← mul_sum]
  ring

theorem scale_adjoint (q ε : ℝ) (x u v : Fin n → ℝ) :
    u ⬝ᵥ blockJ q ε x v = blockJ q ε x u ⬝ᵥ v := by
  let r := √(q * (x ⬝ᵥ x) + ε)
  have eq (w : Fin n → ℝ) : blockJ q ε x w =
      r⁻¹ • w - (q * (x ⬝ᵥ w) / r^3) • x := by
    funext i
    simp only [blockJ, r, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  rw [eq, eq, dotProduct_sub, sub_dotProduct, dotProduct_smul, dotProduct_smul,
    smul_dotProduct, smul_dotProduct, dotProduct_comm u x]
  simp only [smul_eq_mul]
  ring

/-- For every differentiable input path, the slope of the probed output is
the inner product of the full pullback with the input velocity. -/
theorem norm_pullback {x : ℝ → Fin n → ℝ} {v : Fin n → ℝ} (γ β u : Fin n → ℝ) (ε : ℝ)
    (h : ∀ j, HasDerivAt (fun s => x s j) (v j) t)
    (hp : 0 < 1 / n * (removeMean (x t) ⬝ᵥ removeMean (x t)) + ε) :
    HasDerivAt (fun s => ∑ i, u i *
      (γ i * scaleBlock (1 / n) ε (removeMean (x s)) i + β i))
      (normPull ε (x t) γ u ⬝ᵥ v) t := by
  rw [normPull, ← mean_adjoint, ← scale_adjoint]
  unfold dotProduct
  apply HasDerivAt.fun_sum
  intro i _
  convert (centered_slope (1 / n) (γ i) (β i) ε h hp i).const_mul (u i) using 1
  ring

theorem norm_pullback_sum (ε : ℝ) (x γ u : Fin n → ℝ) (hn : 0 < n) :
    ∑ i, normPull ε x γ u i = 0 := by
  have h : (n : ℝ) ≠ 0 := by positivity
  simp [normPull, removeMean, sum_sub_distrib, ← Nat.cast_smul_eq_nsmul ℝ]
  field_simp
  ring

/-- Even a nonlinear rowwise function cannot implement batch-stat BN on
all batches. Vary only row j through a constant batch. -/
theorem bn_not_rowwise (i j : Fin n) (hij : i ≠ j) (γ β ε : ℝ)
    (he : 0 < ε) (hg : γ ≠ 0) :
    ¬ ∃ f : ℝ → ℝ, ∀ x : Fin n → ℝ,
      γ * scaleBlock (1 / n) ε (removeMean x) i + β = f (x i) := by
  rintro ⟨f, hf⟩
  let x := fun (s : ℝ) (k : Fin n) => s * (Pi.single j 1 : Fin n → ℝ) k
  have hu (k : Fin n) : HasDerivAt (fun s => x s k) ((Pi.single j 1 : Fin n → ℝ) k) 0 := by
    simpa [x] using (hasDerivAt_id' (0:ℝ)).mul_const ((Pi.single j 1 : Fin n → ℝ) k)
  have hx : removeMean (x 0) = 0 := by ext; simp [x, removeMean]
  have d := bn_cross_slope i j hij γ β ε he hx hu
  have e : (fun s => γ * scaleBlock (1 / n) ε (removeMean (x s)) i + β) =
      fun _ => f 0 := by
    funext s
    rw [hf]
    simp [x, Pi.single_apply, hij]
  rw [e] at d
  have nz := coupled_bn i j hij (1 / n) γ ε he hg
  rw [cross_entry i j hij _ _ he] at nz
  exact nz (d.unique (hasDerivAt_const _ _))

theorem bn_fixed (μ variance γ β ε : ℝ) (hp : 0 < variance + ε) (x : ℝ) :
    let a := γ / √(variance + ε)
    γ * ((x - μ) / √(variance + ε)) + β = a * x + (β - a * μ) ∧
    HasDerivAt (fun z => γ * ((z - μ) / √(variance + ε)) + β) a x := by
  have hr := (Real.sqrt_pos.mpr hp).ne'
  constructor
  · field_simp
    ring
  · simpa [div_eq_mul_inv] using ((((hasDerivAt_id' x).sub_const μ).div_const
      (√(variance + ε))).const_mul γ).add_const β

/-- Stack one input gradient per row of G. Backpropagation through a
preceding shared linear layer multiplies G on the right by A. -/
theorem ln_gradient_rank {b d : ℕ} (G : Matrix (Fin b) (Fin (n+1)) ℝ)
    (A : Matrix (Fin (n+1)) (Fin d) ℝ) (hz : ∀ i, ∑ j, G i j = 0) :
    (G * A).rank ≤ n := by
  have h : Covariance.center Gᵀ = Gᵀ := by
    ext i j
    simp [Covariance.center, Covariance.meanRow, hz]
  have r := layer_rank G 1 1 1
  simp only [h, transpose_transpose, Matrix.one_mul, Matrix.mul_one] at r
  exact (rank_mul_le_left _ _).trans r

/-- A batch-stat channel sums to zero across the batch. This constraint
survives a shared affine layer on the input side of the normalization. -/
theorem bn_gradient_rank {m d : ℕ} (G : Matrix (Fin (n+1)) (Fin m) ℝ)
    (A : Matrix (Fin m) (Fin d) ℝ) (hz : ∀ j, ∑ i, G i j = 0) :
    (∀ j, ∑ i, (G * A) i j = 0) ∧ (G * A).rank ≤ n := by
  constructor
  · intro j
    simp only [Matrix.mul_apply]
    rw [sum_comm]
    simp [← sum_mul, hz]
  · have r := ln_gradient_rank (d := n+1) Gᵀ 1 (by intro i; exact hz i)
    rw [Matrix.mul_one, rank_transpose] at r
    exact (rank_mul_le_left _ _).trans r

end StableSSL.Projectors
