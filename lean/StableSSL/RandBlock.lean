module

public import Mathlib.Data.Matrix.Basic
public import Mathlib.Algebra.BigOperators.Fin
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import StableSSL.Common
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Orthogonality of signed permuted Walsh-Hadamard mixing and rank-floor reduction
for RandBlockMMSELWLoss in losses/covariance_snr.py. -/
open Finset Matrix

@[expose] public noncomputable section

namespace StableSSL.RandBlock

/-- Unnormalized Walsh-Hadamard matrix indexed by k-bit vectors. -/
def walshHadamard (k : ℕ) : Matrix (Fin k → Bool) (Fin k → Bool) ℝ :=
  Matrix.of fun u v => ∏ i : Fin k, if u i && v i then (-1 : ℝ) else 1

private theorem walsh_entry_mul (k : ℕ) (u v w : Fin k → Bool) (i : Fin k) :
    (if u i && w i then (-1 : ℝ) else 1) * (if v i && w i then (-1 : ℝ) else 1) =
      if (u i != v i) && w i then (-1 : ℝ) else 1 := by
  cases u i <;> cases v i <;> cases w i <;> norm_num

private theorem sum_bool_char (k : ℕ) (d : Fin k → Bool) :
    (∑ w : Fin k → Bool, ∏ i : Fin k, if d i && w i then (-1 : ℝ) else 1) =
      if d = fun _ => false then (2 : ℝ) ^ k else 0 := by
  have hprod :
      (∑ w : Fin k → Bool, ∏ i : Fin k, if d i && w i then (-1 : ℝ) else 1) =
        ∏ i : Fin k, ∑ b : Bool, if d i && b then (-1 : ℝ) else 1 := by
    exact (Fintype.prod_sum (fun i b => if d i && b then (-1 : ℝ) else 1)).symm
  rw [hprod]
  by_cases hd : d = fun _ => false
  · subst hd
    simp
  · simp only [hd, ↓reduceIte]
    have hex : ∃ i : Fin k, d i = true := by
      by_contra hall
      apply hd
      funext i
      cases hdi : d i
      · rfl
      · exact (hall ⟨i, hdi⟩).elim
    obtain ⟨i₀, hi₀⟩ := hex
    refine Finset.prod_eq_zero (mem_univ i₀) ?_
    simp [hi₀]

/-- Exact orthogonality of the Walsh-Hadamard matrix: Hᵀ * H = 2^k • I. -/
theorem walshHadamard_mul_self (k : ℕ) :
    (walshHadamard k)ᵀ * walshHadamard k = ((2 : ℝ) ^ k) • (1 : Matrix (Fin k → Bool) (Fin k → Bool) ℝ) := by
  ext u v
  simp only [Matrix.mul_apply, transpose_apply, walshHadamard, of_apply,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, mul_ite, mul_one, mul_zero]
  have hterm :
      (∑ w : Fin k → Bool,
          (∏ i : Fin k, if w i && u i then (-1 : ℝ) else 1) *
          (∏ i : Fin k, if w i && v i then (-1 : ℝ) else 1)) =
        ∑ w : Fin k → Bool, ∏ i : Fin k, if (u i != v i) && w i then (-1 : ℝ) else 1 := by
    refine sum_congr rfl fun w _ => ?_
    rw [← Finset.prod_mul_distrib]
    refine prod_congr rfl fun i _ => ?_
    simpa [Bool.and_comm] using walsh_entry_mul k u v w i
  rw [hterm, sum_bool_char]
  have hiff : (fun i => u i != v i) = (fun _ => false) ↔ u = v := by
    constructor
    · intro h
      funext i
      have hi := congrFun h i
      cases hu : u i <;> cases hv : v i <;> simp_all
    · intro h
      subst h
      funext i
      simp
  by_cases huv : u = v
  · simp [huv]
  · simp [huv, hiff]

/-- Normalized Walsh-Hadamard matrix H_norm = 2^(-k/2) H is strictly orthogonal. -/
def normHadamard (k : ℕ) : Matrix (Fin k → Bool) (Fin k → Bool) ℝ :=
  (Real.sqrt ((2 : ℝ) ^ k))⁻¹ • walshHadamard k

theorem normHadamard_orthogonal (k : ℕ) :
    (normHadamard k)ᵀ * normHadamard k = 1 := by
  have hpos : (0 : ℝ) < (2 : ℝ) ^ k := by positivity
  dsimp only [normHadamard]
  rw [transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, walshHadamard_mul_self,
    smul_smul, ← mul_inv, Real.mul_self_sqrt hpos.le, inv_mul_cancel₀ hpos.ne', one_smul]

/-- Composing Rademacher signs, normalized Walsh-Hadamard, and a column permutation stays orthogonal. -/
def signedPermutedHadamard (k : ℕ) (s : (Fin k → Bool) → ℝ)
    (π : Equiv.Perm (Fin k → Bool)) : Matrix (Fin k → Bool) (Fin k → Bool) ℝ :=
  diagonal s * normHadamard k * (1 : Matrix (Fin k → Bool) (Fin k → Bool) ℝ).submatrix id π

theorem signedPermutedHadamard_orthogonal (k : ℕ) (s : (Fin k → Bool) → ℝ)
    (hs : ∀ i, s i ^ 2 = 1) (π : Equiv.Perm (Fin k → Bool)) :
    (signedPermutedHadamard k s π)ᵀ * signedPermutedHadamard k s π = 1 := by
  let P : Matrix (Fin k → Bool) (Fin k → Bool) ℝ := (1 : Matrix _ _ ℝ).submatrix id π
  have hP : Pᵀ * P = 1 := by
    ext i j
    simp only [P, Matrix.mul_apply, transpose_apply, submatrix_apply, id_eq, Matrix.one_apply]
    rw [Finset.sum_eq_single (π i)]
    · by_cases hij : i = j
      · subst hij; simp
      · simp [hij, π.injective.ne hij]
    · intro x _ hx
      simp [hx]
    · intro h; exact (h (mem_univ _)).elim
  have hD : (diagonal s)ᵀ * diagonal s = 1 := by
    ext i j
    simp only [Matrix.mul_apply, transpose_apply, diagonal_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single i]
    · by_cases hij : i = j
      · subst hij; simpa [sq] using hs i
      · simp [hij]
    · intro x _ hx
      simp [hx]
    · intro h; exact (h (mem_univ _)).elim
  calc
    (signedPermutedHadamard k s π)ᵀ * signedPermutedHadamard k s π
      = Pᵀ * ((normHadamard k)ᵀ * ((diagonal s)ᵀ * diagonal s) * normHadamard k) * P := by
        simp only [signedPermutedHadamard, P, transpose_mul, Matrix.mul_assoc]
    _ = Pᵀ * ((normHadamard k)ᵀ * normHadamard k) * P := by
        rw [hD, Matrix.mul_one]
    _ = Pᵀ * P := by
        rw [normHadamard_orthogonal, Matrix.mul_one]
    _ = 1 := hP

/-- Strict reduction of the centered-centroid rank floor when splitting D into blocks of width d_g < D. -/
theorem randblock_rank_floor_lt {b d_g D : ℕ} (hb : 0 < b) (hdg : 0 < d_g)
    (h1 : d_g < D) (h2 : b < D) :
    1 - (min d_g b : ℝ) / (d_g : ℝ) < 1 - (min D b : ℝ) / (D : ℝ) := by
  have hdg_pos : (0 : ℝ) < d_g := by exact_mod_cast hdg
  have hD_pos : (0 : ℝ) < D := by exact_mod_cast (lt_trans hdg h1)
  have hminD : (min D b : ℝ) = (b : ℝ) := by exact_mod_cast Nat.min_eq_right (Nat.le_of_lt h2)
  rw [hminD]
  by_cases hle : d_g ≤ b
  · have hmindg : (min d_g b : ℝ) = (d_g : ℝ) := by exact_mod_cast Nat.min_eq_left hle
    rw [hmindg, div_self hdg_pos.ne', sub_self]
    have : (b : ℝ) / (D : ℝ) < 1 := (div_lt_one hD_pos).mpr (by exact_mod_cast h2)
    linarith
  · have hlt_nat : b < d_g := Nat.lt_of_not_ge hle
    have hmindg : (min d_g b : ℝ) = (b : ℝ) := by exact_mod_cast Nat.min_eq_right (Nat.le_of_lt hlt_nat)
    rw [hmindg]
    have hb_pos : (0 : ℝ) < b := by exact_mod_cast hb
    have hlt : (b : ℝ) / (D : ℝ) < (b : ℝ) / (d_g : ℝ) :=
      div_lt_div_of_pos_left hb_pos hdg_pos (by exact_mod_cast h1)
    linarith

end StableSSL.RandBlock
