module

public import StableSSL.Common
public import StableSSL.Covariance
public import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Single-factorization nested Cholesky MMSE, block-orthogonal invariance vs
cross-block symmetry breaking, and the shielded residual-isometric Gram bound. -/
open Finset Matrix StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.NestedMMSE

variable {B D k : ℕ}

/-- Prefix embedding of `Fin k` into `Fin D` for `k ≤ D`. -/
def prefixEmb (h : k ≤ D) : Fin k → Fin D := Fin.castLE h

/-- Leading `k × k` principal submatrix of a `D × D` matrix. -/
def leadBlock (h : k ≤ D) (A : Mat D) : Mat k :=
  A.submatrix (prefixEmb h) (prefixEmb h)

/-- Leading `k` rows of a `D × B` matrix. -/
def leadRows (h : k ≤ D) (M : Matrix (Fin D) (Fin B) ℝ) : Matrix (Fin k) (Fin B) ℝ :=
  M.submatrix (prefixEmb h) id

/-- Leading `k` columns of a `B × D` matrix. -/
def leadCols (h : k ≤ D) (C : Matrix (Fin B) (Fin D) ℝ) : Matrix (Fin B) (Fin k) ℝ :=
  C.submatrix id (prefixEmb h)

theorem frobSq_nonneg {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : 0 ≤ frobSq A := by
  unfold frobSq
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Lower-triangularity is inherited by every leading `k × k` principal block. -/
theorem leadBlock_isLowerTriangular {L : Mat D} (h : k ≤ D) (hl : L.IsLowerTriangular) :
    (leadBlock h L).IsLowerTriangular := by
  intro i j hij
  exact hl (show (prefixEmb h i : ℕ) < (prefixEmb h j : ℕ) from hij)

/-- The leading `k` rows of `L * M` depend only on the leading `k` rows of `M`
when `L` is lower-triangular. -/
theorem lowerTri_leadRows_mul {L : Mat D} (h : k ≤ D) (hl : L.IsLowerTriangular)
    (M : Matrix (Fin D) (Fin B) ℝ) :
    leadRows h (L * M) = leadBlock h L * leadRows h M := by
  ext i j
  simp only [leadRows, leadBlock, prefixEmb, submatrix_apply, id_eq, Matrix.mul_apply]
  have hsum :
      ∑ x : Fin D, L (Fin.castLE h i) x * M x j =
        ∑ x ∈ (univ : Finset (Fin k)).map (Fin.castLEEmb h), L (Fin.castLE h i) x * M x j := by
    symm
    apply Finset.sum_subset (Finset.subset_univ _)
    intro x _ hx
    have hgt : (i : ℕ) < (x : ℕ) := by
      by_contra hle
      push Not at hle
      have hxlt : (x : ℕ) < k := Nat.lt_of_le_of_lt hle i.isLt
      apply hx
      exact Finset.mem_map.mpr ⟨⟨x, hxlt⟩, Finset.mem_univ _, by ext; rfl⟩
    have hzero : L (Fin.castLE h i) x = 0 := hl hgt
    rw [hzero, zero_mul]
  rw [hsum, Finset.sum_map]
  rfl

/-- Leading `k × k` principal block of `L * Lᵀ` equals `(L_{1:k}) * (L_{1:k})ᵀ`
for any lower-triangular `L`. -/
theorem cholesky_prefix_block {L : Mat D} (h : k ≤ D) (hl : L.IsLowerTriangular) :
    leadBlock h (L * Lᵀ) = leadBlock h L * (leadBlock h L)ᵀ := by
  ext i j
  change (L * Lᵀ) (Fin.castLE h i) (Fin.castLE h j) =
    (leadBlock h L * (leadBlock h L)ᵀ) i j
  rw [Matrix.mul_apply, Matrix.mul_apply]
  simp only [leadBlock, prefixEmb, submatrix_apply, transpose_apply]
  have hsum :
      ∑ x : Fin D, L (Fin.castLE h i) x * L (Fin.castLE h j) x =
        ∑ x ∈ (univ : Finset (Fin k)).map (Fin.castLEEmb h),
          L (Fin.castLE h i) x * L (Fin.castLE h j) x := by
    symm
    apply Finset.sum_subset (Finset.subset_univ _)
    intro x _ hx
    have hgt : (i : ℕ) < (x : ℕ) := by
      by_contra hle
      push Not at hle
      have hxlt : (x : ℕ) < k := Nat.lt_of_le_of_lt hle i.isLt
      apply hx
      exact Finset.mem_map.mpr ⟨⟨x, hxlt⟩, Finset.mem_univ _, by ext; rfl⟩
    have hzero : L (Fin.castLE h i) x = 0 := hl hgt
    rw [hzero, zero_mul]
  rw [hsum, Finset.sum_map]
  rfl

/-- If `L` is lower-triangular with unit determinant, then every leading `k × k`
block `L_{1:k}` also has unit determinant. -/
theorem leadBlock_isUnit_det {L : Mat D} (h : k ≤ D) (hl : L.IsLowerTriangular)
    (hu : IsUnit L.det) : IsUnit (leadBlock h L).det := by
  rw [isUnit_iff_ne_zero] at hu ⊢
  rw [det_of_isLowerTriangular _ hl, Finset.prod_ne_zero_iff] at hu
  rw [det_of_isLowerTriangular _ (leadBlock_isLowerTriangular h hl), Finset.prod_ne_zero_iff]
  intro i _
  exact hu (prefixEmb h i) (Finset.mem_univ _)

/-- Single triangular solve identity: for lower-triangular invertible `L`,
the leading `k` rows of `L⁻¹ * M` equal `(L_{1:k})⁻¹ * M_{1:k}`. -/
theorem cholesky_prefix_solve {L : Mat D} (h : k ≤ D) (hl : L.IsLowerTriangular)
    (hu : IsUnit L.det) (M : Matrix (Fin D) (Fin B) ℝ) :
    leadRows h (L⁻¹ * M) = (leadBlock h L)⁻¹ * leadRows h M := by
  have huk : IsUnit (leadBlock h L).det := leadBlock_isUnit_det h hl hu
  have hmul : leadBlock h L * leadRows h (L⁻¹ * M) = leadRows h M := by
    rw [← lowerTri_leadRows_mul h hl (L⁻¹ * M), ← Matrix.mul_assoc,
      mul_nonsing_inv _ hu, Matrix.one_mul]
  calc
    leadRows h (L⁻¹ * M)
        = (leadBlock h L)⁻¹ * (leadBlock h L * leadRows h (L⁻¹ * M)) := by
          rw [← Matrix.mul_assoc, nonsing_inv_mul _ huk, Matrix.one_mul]
    _ = (leadBlock h L)⁻¹ * leadRows h M := by rw [hmul]

/-- Leading `k × k` scatter equals scatter of leading `k` columns. -/
theorem leadBlock_scatter (h : k ≤ D) (C : Matrix (Fin B) (Fin D) ℝ) (d : ℝ) :
    leadBlock h (scatter C d) = scatter (leadCols h C) d := by
  ext i j
  change d⁻¹ * (Cᵀ * C) (Fin.castLE h i) (Fin.castLE h j) =
    d⁻¹ * ((leadCols h C)ᵀ * leadCols h C) i j
  rw [Matrix.mul_apply, Matrix.mul_apply]
  rfl

/-- Exact single-factorization nested Pillai identity: solving `Y = L⁻¹ Cᵀ` once
gives the exact prefix MMSE loss `1 - ||Y_{1:k}||_F² / (B k)` for every `k ≤ D`. -/
theorem cholesky_prefix_pillai {C : Matrix (Fin B) (Fin D) ℝ} {N L : Mat D}
    (h : k ≤ D) (hl : L.IsLowerTriangular) (hu : IsUnit L.det)
    (ht : L * Lᵀ = N + scatter C B) (hb : 0 < B) (hk : 0 < k) :
    mmse (leadBlock h N) (leadBlock h N + scatter (leadCols h C) B) =
      1 - frobSq (leadRows h (L⁻¹ * Cᵀ)) / ((B : ℝ) * k) := by
  have huk : IsUnit (leadBlock h L).det := leadBlock_isUnit_det h hl hu
  have htk : leadBlock h L * (leadBlock h L)ᵀ =
      leadBlock h N + scatter (leadCols h C) B := by
    rw [← cholesky_prefix_block h hl, ht, ← leadBlock_scatter h C B]
    ext i j
    rfl
  have hrows : leadRows h Cᵀ = (leadCols h C)ᵀ := by
    ext i j
    rfl
  rw [cholesky_prefix_solve h hl hu Cᵀ, hrows]
  exact pillai_factor htk huk hb hk

/-- Block-diagonal congruence on `Fin (k1 + k2)` preserves both prefix `k1` and full MMSE. -/
theorem nested_block_orth_invariant {k1 k2 : ℕ}
    (N T : Mat (k1 + k2)) (Q1 : Mat k1) (Q2 : Mat k2)
    (hq1 : IsUnit Q1.det) (hq2 : IsUnit Q2.det) :
    let hle : k1 ≤ k1 + k2 := Nat.le_add_right k1 k2
    let Q : Mat (k1 + k2) :=
      (Matrix.fromBlocks Q1 0 0 Q2).submatrix finSumFinEquiv.symm finSumFinEquiv.symm
    mmse (leadBlock hle (Q * N * Qᵀ)) (leadBlock hle (Q * T * Qᵀ)) =
      mmse (leadBlock hle N) (leadBlock hle T) ∧
    mmse (Q * N * Qᵀ) (Q * T * Qᵀ) = mmse N T := by
  intro hle Q
  have hq : IsUnit Q.det := by
    dsimp only [Q]
    rw [Matrix.det_submatrix_equiv_self finSumFinEquiv.symm, Matrix.det_fromBlocks_zero₂₁]
    exact hq1.mul hq2
  have hlead_mul : ∀ A : Mat (k1 + k2),
      leadBlock hle (Q * A * Qᵀ) = Q1 * leadBlock hle A * Q1ᵀ := by
    intro A
    ext i j
    have hQrow : ∀ (a : Fin k1) (x : Fin (k1 + k2)),
        Q (Fin.castLE hle a) x =
          if hx : (x : ℕ) < k1 then Q1 a ⟨x, hx⟩ else 0 := by
      intro a x
      dsimp only [Q]
      rw [Matrix.submatrix_apply]
      have ha : finSumFinEquiv.symm (Fin.castLE hle a) = Sum.inl a := by
        apply finSumFinEquiv.injective
        simp only [Equiv.apply_symm_apply, finSumFinEquiv_apply_left]
        rfl
      rw [ha]
      rcases hxs : finSumFinEquiv.symm x with x1 | x2
      · have hx_eq : x = Fin.castLE hle x1 := by
          have h1 := congrArg finSumFinEquiv hxs
          rw [Equiv.apply_symm_apply, finSumFinEquiv_apply_left] at h1
          exact h1
        subst hx_eq
        simp [Matrix.fromBlocks_apply₁₁, x1.isLt]
      · have hx_eq : x = Fin.natAdd k1 x2 := by
          have h1 := congrArg finSumFinEquiv hxs
          rw [Equiv.apply_symm_apply, finSumFinEquiv_apply_right] at h1
          exact h1
        subst hx_eq
        have hnot : ¬(k1 + (x2 : ℕ) < k1) := by omega
        simp [Matrix.fromBlocks_apply₁₂, hnot]
    change (Q * A * Qᵀ) (Fin.castLE hle i) (Fin.castLE hle j) =
      (Q1 * leadBlock hle A * Q1ᵀ) i j
    simp only [Matrix.mul_apply, transpose_apply]
    have houter :
        ∑ y : Fin (k1 + k2), (∑ x : Fin (k1 + k2), Q (Fin.castLE hle i) x * A x y) *
          Q (Fin.castLE hle j) y =
        ∑ y ∈ (univ : Finset (Fin k1)).map (Fin.castLEEmb hle),
          (∑ x ∈ (univ : Finset (Fin k1)).map (Fin.castLEEmb hle),
            Q (Fin.castLE hle i) x * A x y) * Q (Fin.castLE hle j) y := by
      symm
      calc
        ∑ y ∈ (univ : Finset (Fin k1)).map (Fin.castLEEmb hle),
            (∑ x ∈ (univ : Finset (Fin k1)).map (Fin.castLEEmb hle),
              Q (Fin.castLE hle i) x * A x y) * Q (Fin.castLE hle j) y
            = ∑ y ∈ (univ : Finset (Fin k1)).map (Fin.castLEEmb hle),
                (∑ x : Fin (k1 + k2), Q (Fin.castLE hle i) x * A x y) *
                  Q (Fin.castLE hle j) y := by
              refine Finset.sum_congr rfl fun y _ => congrArg (· * _) ?_
              apply Finset.sum_subset (Finset.subset_univ _)
              intro x _ hx
              have hge : ¬((x : ℕ) < k1) := fun hlt =>
                hx (Finset.mem_map.mpr ⟨⟨x, hlt⟩, Finset.mem_univ _, by ext; rfl⟩)
              simp [hQrow i x, hge]
        _ = ∑ y : Fin (k1 + k2),
              (∑ x : Fin (k1 + k2), Q (Fin.castLE hle i) x * A x y) *
                Q (Fin.castLE hle j) y := by
              apply Finset.sum_subset (Finset.subset_univ _)
              intro y _ hy
              have hge : ¬((y : ℕ) < k1) := fun hlt =>
                hy (Finset.mem_map.mpr ⟨⟨y, hlt⟩, Finset.mem_univ _, by ext; rfl⟩)
              simp [hQrow j y, hge]
    rw [houter, Finset.sum_map]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [Finset.sum_map]
    simp only [Fin.castLEEmb_apply]
    have hy : Q (Fin.castLE hle j) (Fin.castLE hle y) = Q1 j y := by
      simp [hQrow j (Fin.castLE hle y), y.isLt]
    rw [hy]
    congr 1
    refine Finset.sum_congr rfl fun x _ => ?_
    have hx : Q (Fin.castLE hle i) (Fin.castLE hle x) = Q1 i x := by
      simp [hQrow i (Fin.castLE hle x), x.isLt]
    rw [hx]
    rfl
  rw [hlead_mul N, hlead_mul T]
  exact ⟨(congruence (leadBlock hle N) (leadBlock hle T) Q1 hq1).1, (congruence N T Q hq).1⟩

/-- Cross-block orthogonal rotation (2×2 coordinate swap) preserves full-width MMSE
while strictly changing the `k = 1` prefix MMSE. -/
theorem nested_cross_block_breaks :
    let N : Mat 2 := !![1, 0; 0, 1]
    let T : Mat 2 := !![2, 0; 0, 5]
    let Q : Mat 2 := !![0, 1; 1, 0]
    let h12 : 1 ≤ 2 := by omega
    Q * Qᵀ = 1 ∧
    mmse (Q * N * Qᵀ) (Q * T * Qᵀ) = mmse N T ∧
    mmse (leadBlock h12 (Q * N * Qᵀ)) (leadBlock h12 (Q * T * Qᵀ)) ≠
      mmse (leadBlock h12 N) (leadBlock h12 T) := by
  intro N T Q h12
  have hqq : Q * Qᵀ = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Q, Matrix.mul_apply, Fin.sum_univ_two]
  have hqu : IsUnit Q.det := by
    have : Q.det = -1 := by norm_num [Q, Matrix.det_fin_two]
    rw [this]
    exact isUnit_iff_ne_zero.mpr (by norm_num)
  refine ⟨hqq, (congruence N T Q hqu).1, ?_⟩
  have hQNQ : leadBlock h12 (Q * N * Qᵀ) = !![(1 : ℝ)] := by
    ext i j; fin_cases i; fin_cases j
    change (Q * N * Qᵀ) 0 0 = 1
    simp [Q, N, Matrix.mul_apply, Fin.sum_univ_two]
  have hQTQ : leadBlock h12 (Q * T * Qᵀ) = !![(5 : ℝ)] := by
    ext i j; fin_cases i; fin_cases j
    change (Q * T * Qᵀ) 0 0 = 5
    simp [Q, T, Matrix.mul_apply, Fin.sum_univ_two]
  have hN1 : leadBlock h12 N = !![(1 : ℝ)] := by
    ext i j; fin_cases i; fin_cases j
    simp [leadBlock, prefixEmb, N]
  have hT1 : leadBlock h12 T = !![(2 : ℝ)] := by
    ext i j; fin_cases i; fin_cases j
    simp [leadBlock, prefixEmb, T]
  rw [hQNQ, hQTQ, hN1, hT1]
  have hinv5 : (!![(5 : ℝ)])⁻¹ = !![(5 : ℝ)⁻¹] := by
    apply Matrix.inv_eq_right_inv
    ext i j; fin_cases i; fin_cases j
    norm_num [Matrix.mul_apply]
  have hinv2 : (!![(2 : ℝ)])⁻¹ = !![(2 : ℝ)⁻¹] := by
    apply Matrix.inv_eq_right_inv
    ext i j; fin_cases i; fin_cases j
    norm_num [Matrix.mul_apply]
  simp only [mmse, hinv5, hinv2, Matrix.trace, Matrix.diag, Fin.sum_univ_one]
  norm_num

/-- Submultiplicativity of squared Frobenius norm: `frobSq (A * B) ≤ frobSq A * frobSq B`. -/
theorem frobSq_mul_le {m n p : ℕ} (A : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin n) (Fin p) ℝ) :
    frobSq (A * B) ≤ frobSq A * frobSq B := by
  unfold frobSq
  calc
    ∑ i, ∑ j, ((A * B) i j) ^ 2
        = ∑ i, ∑ j, (∑ r, A i r * B r j) ^ 2 := by simp [Matrix.mul_apply]
    _ ≤ ∑ i, ∑ j, (∑ r, A i r ^ 2) * (∑ r, B r j ^ 2) := by
          refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
          exact Finset.sum_mul_sq_le_sq_mul_sq univ (fun r => A i r) (fun r => B r j)
    _ = (∑ i, ∑ r, A i r ^ 2) * (∑ j, ∑ r, B r j ^ 2) := by
          simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
    _ = (∑ i, ∑ r, A i r ^ 2) * (∑ r, ∑ j, B r j ^ 2) := by
          rw [Finset.sum_comm (s := univ) (t := univ) (f := fun j r => B r j ^ 2)]

/-- Triangle inequality for Frobenius norms in `frobSq` form:
`√(frobSq (A + B)) ≤ √(frobSq A) + √(frobSq B)`. -/
theorem sqrt_frobSq_add_le {m n : ℕ} (A B : Matrix (Fin m) (Fin n) ℝ) :
    Real.sqrt (frobSq (A + B)) ≤ Real.sqrt (frobSq A) + Real.sqrt (frobSq B) := by
  have hA : 0 ≤ frobSq A := frobSq_nonneg A
  have hB : 0 ≤ frobSq B := frobSq_nonneg B
  have hcs :
      ∑ i, ∑ j, A i j * B i j ≤ Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := by
    have hsq :
        (∑ p : Fin m × Fin n, A p.1 p.2 * B p.1 p.2) ^ 2 ≤
          (∑ p : Fin m × Fin n, A p.1 p.2 ^ 2) * (∑ p : Fin m × Fin n, B p.1 p.2 ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq univ (fun p : Fin m × Fin n => A p.1 p.2)
        (fun p : Fin m × Fin n => B p.1 p.2)
    have h1 : ∑ p : Fin m × Fin n, A p.1 p.2 * B p.1 p.2 = ∑ i, ∑ j, A i j * B i j := by
      rw [Fintype.sum_prod_type]
    have h2 : ∑ p : Fin m × Fin n, A p.1 p.2 ^ 2 = frobSq A := by
      rw [Fintype.sum_prod_type]; rfl
    have h3 : ∑ p : Fin m × Fin n, B p.1 p.2 ^ 2 = frobSq B := by
      rw [Fintype.sum_prod_type]; rfl
    rw [h1, h2, h3] at hsq
    calc
      ∑ i, ∑ j, A i j * B i j
          ≤ |∑ i, ∑ j, A i j * B i j| := le_abs_self _
      _ = Real.sqrt ((∑ i, ∑ j, A i j * B i j) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
      _ ≤ Real.sqrt (frobSq A * frobSq B) := Real.sqrt_le_sqrt hsq
      _ = Real.sqrt (frobSq A) * Real.sqrt (frobSq B) := Real.sqrt_mul hA _
  have hexpand :
      frobSq (A + B) = frobSq A + 2 * (∑ i, ∑ j, A i j * B i j) + frobSq B := by
    unfold frobSq
    simp only [Matrix.add_apply, add_sq, Finset.sum_add_distrib, Finset.mul_sum]
    have h2 : ∑ i, ∑ j, 2 * A i j * B i j = ∑ i, ∑ j, 2 * (A i j * B i j) := by
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [h2]
  rw [← Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))]
  apply Real.sqrt_le_sqrt
  have hsq_rhs :
      (Real.sqrt (frobSq A) + Real.sqrt (frobSq B)) ^ 2 =
        frobSq A + 2 * (Real.sqrt (frobSq A) * Real.sqrt (frobSq B)) + frobSq B := by
    rw [add_sq, Real.sq_sqrt hA, Real.sq_sqrt hB]
    ring
  linarith

/-- Shielded residual-isometric Gram distortion bound (energy-normalized):
for any `X, F : Matrix (Fin B) (Fin D) ℝ` with `‖F‖_F² ≤ ρ² ‖X‖_F²` (`ρ ≥ 0`),
`‖(X + F)(X + F)ᵀ - X Xᵀ‖_F ≤ (2 ρ + ρ²) ‖X‖_F²`. -/
theorem residual_isometric_gram_bound {ρ : ℝ} (hρ : 0 ≤ ρ)
    (X F : Matrix (Fin B) (Fin D) ℝ) (hF : frobSq F ≤ ρ ^ 2 * frobSq X) :
    Real.sqrt (frobSq ((X + F) * (X + F)ᵀ - X * Xᵀ)) ≤ (2 * ρ + ρ ^ 2) * frobSq X := by
  have hX : 0 ≤ frobSq X := frobSq_nonneg X
  have hF0 : 0 ≤ frobSq F := frobSq_nonneg F
  have hFt : frobSq Fᵀ = frobSq F := by
    unfold frobSq
    rw [Finset.sum_comm]
    rfl
  have hXt : frobSq Xᵀ = frobSq X := by
    unfold frobSq
    rw [Finset.sum_comm]
    rfl
  have hdiff :
      (X + F) * (X + F)ᵀ - X * Xᵀ = (X * Fᵀ + F * Xᵀ) + F * Fᵀ := by
    rw [transpose_add, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul]
    abel
  rw [hdiff]
  have h1 := sqrt_frobSq_add_le (X * Fᵀ + F * Xᵀ) (F * Fᵀ)
  have h2 := sqrt_frobSq_add_le (X * Fᵀ) (F * Xᵀ)
  have hXF : Real.sqrt (frobSq (X * Fᵀ)) ≤ ρ * frobSq X := by
    have hm : frobSq (X * Fᵀ) ≤ (ρ * frobSq X) ^ 2 := by
      calc
        frobSq (X * Fᵀ) ≤ frobSq X * frobSq Fᵀ := frobSq_mul_le X Fᵀ
        _ = frobSq X * frobSq F := by rw [hFt]
        _ ≤ frobSq X * (ρ ^ 2 * frobSq X) := mul_le_mul_of_nonneg_left hF hX
        _ = (ρ * frobSq X) ^ 2 := by ring
    exact (Real.sqrt_le_sqrt hm).trans_eq (Real.sqrt_sq (mul_nonneg hρ hX))
  have hFX : Real.sqrt (frobSq (F * Xᵀ)) ≤ ρ * frobSq X := by
    have hm : frobSq (F * Xᵀ) ≤ (ρ * frobSq X) ^ 2 := by
      calc
        frobSq (F * Xᵀ) ≤ frobSq F * frobSq Xᵀ := frobSq_mul_le F Xᵀ
        _ = frobSq F * frobSq X := by rw [hXt]
        _ ≤ (ρ ^ 2 * frobSq X) * frobSq X := mul_le_mul_of_nonneg_right hF hX
        _ = (ρ * frobSq X) ^ 2 := by ring
    exact (Real.sqrt_le_sqrt hm).trans_eq (Real.sqrt_sq (mul_nonneg hρ hX))
  have hFF : Real.sqrt (frobSq (F * Fᵀ)) ≤ ρ ^ 2 * frobSq X := by
    have hm : frobSq (F * Fᵀ) ≤ (ρ ^ 2 * frobSq X) ^ 2 := by
      calc
        frobSq (F * Fᵀ) ≤ frobSq F * frobSq Fᵀ := frobSq_mul_le F Fᵀ
        _ = frobSq F * frobSq F := by rw [hFt]
        _ ≤ (ρ ^ 2 * frobSq X) * (ρ ^ 2 * frobSq X) :=
          mul_le_mul hF hF hF0 (mul_nonneg (sq_nonneg ρ) hX)
        _ = (ρ ^ 2 * frobSq X) ^ 2 := by ring
    exact (Real.sqrt_le_sqrt hm).trans_eq (Real.sqrt_sq (mul_nonneg (sq_nonneg ρ) hX))
  linarith

end StableSSL.NestedMMSE
