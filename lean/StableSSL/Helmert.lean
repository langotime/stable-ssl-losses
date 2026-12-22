module

public import StableSSL.Covariance
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Order.Interval.Finset.Fin
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Helmert contrasts and direct centering in losses/covariance_snr.py. -/
open Matrix Finset

@[expose] public noncomputable section

namespace StableSSL.Covariance

variable {n D : ℕ}

/-- helmert n has n + 1 rows and n columns. Zero-based column j has k = j + 1 positive
entries, then one negative entry at row k. -/
def helmert (n : ℕ) : Matrix (Fin (n + 1)) (Fin n) ℝ :=
  of fun i j =>
    let k : ℝ := j.succ.val
    ((if i < j.succ then 1 else 0) - (if i = j.succ then k else 0)) /
      Real.sqrt (k * (k + 1))

/-- Apply a contrast to one feature without materializing the matrix. -/
theorem helmert_dot (j : Fin n) (x : Fin (n + 1) → ℝ) :
    let k : ℝ := j.succ.val
    (∑ i, helmert n i j * x i) =
      ((∑ i ∈ Iio j.succ, x i) - k * x j.succ) / Real.sqrt (k * (k + 1)) := by
  have h : univ.filter (fun i => i < j.succ) = Iio j.succ := by ext; simp
  simp only [helmert, of_apply, div_mul_eq_mul_div, ← sum_div, sub_mul, ite_mul,
    one_mul, zero_mul, sum_sub_distrib, sum_ite_eq', mem_univ, ite_true, ← sum_filter, h]

theorem helmert_zero_sum (j : Fin n) : (∑ i, helmert n i j) = 0 := by
  simpa [Fin.card_Iio] using helmert_dot j (fun _ => 1)

theorem helmert_orthonormal (n : ℕ) : (helmert n)ᵀ * helmert n = 1 := by
  have upper (j l : Fin n) (h : j ≤ l) :
      (∑ i, helmert n i j * helmert n i l) = if j = l then 1 else 0 := by
    rw [helmert_dot j (fun i => helmert n i l)]
    have initial : (∑ i ∈ Iio j.succ, helmert n i l) =
        (j.succ.val : ℝ) * (1 / Real.sqrt (l.succ.val * ((l.succ.val : ℝ) + 1))) := by
      rw [← nsmul_eq_mul, ← Fin.card_Iio, ← sum_const]
      refine sum_congr rfl fun i hi => ?_
      have lt : i < l.succ := (mem_Iio.mp hi).trans_le (Fin.succ_le_succ_iff.mpr h)
      simp [helmert, lt, lt.ne]
    rw [initial]
    rcases h.eq_or_lt with rfl | lt
    · simp only [helmert, of_apply, lt_self_iff_false, ite_false, ite_true, zero_sub]
      have hk : 0 < (j.succ.val : ℝ) := by
        rw [Fin.val_succ]
        positivity
      field_simp
      rw [Real.sq_sqrt (by positivity)]
      ring
    · have hlt := Fin.succ_lt_succ_iff.mpr lt
      simp [helmert, hlt, hlt.ne, lt.ne]
  ext j l
  rw [Matrix.mul_apply, Matrix.one_apply]
  simp only [transpose_apply]
  rcases le_total j l with h | h
  · exact upper j l h
  · simpa only [mul_comm, eq_comm] using upper l j h

/-- Completing Q with the constant direction gives the centering projector. -/
theorem helmert_projector (n : ℕ) :
    helmert n * (helmert n)ᵀ = 1 - of (fun _ _ => ((n : ℝ) + 1)⁻¹) := by
  let Q := helmert n
  let c : Matrix (Fin (n + 1)) Unit ℝ := of fun _ _ => 1
  let a := ((n : ℝ) + 1)⁻¹
  have hc : Qᵀ * c = 0 := by ext; simp [Q, c, Matrix.mul_apply, helmert_zero_sum]
  have hc' : cᵀ * Q = 0 := by rw [← transpose_transpose Q, ← transpose_mul, hc, transpose_zero]
  have ha : a • cᵀ * c = 1 := by
    ext i j
    simp [a, c, Matrix.mul_apply, mul_inv_cancel₀ (by positivity : (n : ℝ) + 1 ≠ 0)]
  have h : fromRows Qᵀ (a • cᵀ) * fromCols Q c = 1 := by
    rw [fromRows_mul_fromCols, hc, ha, Matrix.smul_mul, hc', smul_zero,
      helmert_orthonormal, fromBlocks_one]
  rw [Matrix.mul_eq_one_comm_of_card_eq _ _ _ (by simp), fromCols_mul_fromRows] at h
  have hcc : c * (a • cᵀ) = of (fun _ _ => a) := by ext; simp [c, Matrix.mul_apply]
  rw [hcc] at h
  exact eq_sub_of_add_eq h

def meanRow (Z : Matrix (Fin n) (Fin D) ℝ) (j : Fin D) : ℝ := (∑ i, Z i j) / n

def center (Z : Matrix (Fin n) (Fin D) ℝ) : Matrix (Fin n) (Fin D) ℝ :=
  of fun i j => Z i j - meanRow Z j

/-- Lifting the contrast coordinates reconstructs the centered rows. -/
theorem helmert_center (Z : Matrix (Fin (n + 1)) (Fin D) ℝ) :
    helmert n * ((helmert n)ᵀ * Z) = center Z := by
  rw [← Matrix.mul_assoc, helmert_projector, Matrix.sub_mul, Matrix.one_mul]
  ext i j
  simp [center, meanRow, Matrix.mul_apply, ← Finset.mul_sum, div_eq_inv_mul]

/-- The contrast and centered matrices have different heights but the same feature Gram. -/
theorem helmert_gram (Z : Matrix (Fin (n + 1)) (Fin D) ℝ) :
    ((helmert n)ᵀ * Z)ᵀ * ((helmert n)ᵀ * Z) = (center Z)ᵀ * center Z := by
  rw [← helmert_center, transpose_mul (helmert n), Matrix.mul_assoc,
    ← Matrix.mul_assoc (helmert n)ᵀ, helmert_orthonormal, Matrix.one_mul]

def contrasts (Z : Matrix (Fin (n + 1)) (Fin D) ℝ) (d : ℝ) : Matrix (Fin n) (Fin D) ℝ :=
  (Real.sqrt d)⁻¹ • ((helmert n)ᵀ * Z)

theorem contrast_scatter (Z : Matrix (Fin (n + 1)) (Fin D) ℝ) {d : ℝ} (hd : 0 < d) :
    (contrasts Z d)ᵀ * contrasts Z d = scatter (center Z) d := by
  rw [contrasts, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    ← sq, inv_pow, Real.sq_sqrt hd.le, helmert_gram, scatter]

variable {B V : ℕ}

/-- Flatten (object, row) in the order of the PyTorch reshape. -/
def stackRows (Z : Fin B → Matrix (Fin V) (Fin D) ℝ) : Matrix (Fin (B * V)) (Fin D) ℝ :=
  of fun i => Z (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

private theorem stack_gram (Z : Fin B → Matrix (Fin V) (Fin D) ℝ) :
    (stackRows Z)ᵀ * stackRows Z = ∑ i, (Z i)ᵀ * Z i := by
  ext j k
  rw [Matrix.mul_apply, ← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [stackRows, of_apply, transpose_apply, Equiv.symm_apply_apply,
    Matrix.sum_apply, Matrix.mul_apply]

/-- X and Y are the two inputs to mmse_woodbury. Here B = b + 1 and V = v + 1. -/
theorem helmert_anova {b v : ℕ} (Z : Fin (b + 1) → Matrix (Fin (v + 1)) (Fin D) ℝ)
    (hv : 0 < v) :
    let d : ℝ := (b + 1 : ℕ) * v
    let M := of fun i => meanRow (Z i)
    let X := stackRows fun i => contrasts (Z i) d
    let Y := contrasts M (b + 1 : ℕ)
    Xᵀ * X = scatter (stackRows fun i => center (Z i)) d ∧
    Yᵀ * Y = scatter (center M) (b + 1 : ℕ) := by
  intro d M X Y
  have hd : 0 < d := by unfold d; positivity
  refine ⟨?_, contrast_scatter M (by positivity)⟩
  unfold X
  rw [stack_gram, scatter, stack_gram, Finset.smul_sum]
  exact sum_congr rfl fun i _ => contrast_scatter (Z i) hd

end StableSSL.Covariance
