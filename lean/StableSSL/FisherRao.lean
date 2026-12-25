module

public import StableSSL.Common
public import StableSSL.Covariance
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Simplicial chordal-Hellinger / local Fisher-Rao geometry for `SimplicialHellingerProjector`
in `losses/projector_design.py`:
1. Radius-2 positive-orthant embedding `ψ(p)_k = 2 √p_k` and product norm `4L`.
2. Chordal Hellinger distance `‖ψ(p) - ψ(q)‖² = 8 (1 - ∑ √(p_k q_k))` and nonnegative inner product.
3. Local Riemannian Fisher-Rao tangent metric pullback `⟨Dψ_p[u], Dψ_p[v]⟩ = ∑ u_k v_k / p_k` on
   the open simplex `p_k > 0`.
4. Exact log-domain softmax equivalence and algebraic `BlockL2(exp(a / (2 τ)))` identity.
5. One-hot corner-collapse linear-dependence and rank-drop obstruction
   (`corner_collapse_block_sum_zero` and `corner_collapse_rank_le`: `rank(Zc) ≤ L * K - L`,
   proved via linear independence of the `L` disjoint block-indicator null vectors). -/

open Finset Matrix Real StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.FisherRao

variable {B K L : ℕ}

/-- Radius-2 square-root (chordal-Hellinger / local Fisher-Rao) simplex embedding. -/
def hellingerEmbed (p : Fin K → ℝ) (k : Fin K) : ℝ :=
  2 * Real.sqrt (p k)

/-- Softmax probability vector at temperature `τ`. -/
def softmax (a : Fin K → ℝ) (τ : ℝ) (k : Fin K) : ℝ :=
  Real.exp (a k / τ) / ∑ j : Fin K, Real.exp (a j / τ)

/-- Squared Hellinger distance `d_H²(p, q) = 1 - ∑_k √(p_k q_k)` on the simplex. -/
def hellingerDistSq (p q : Fin K → ℝ) : ℝ :=
  1 - ∑ k : Fin K, Real.sqrt (p k * q k)

theorem hellingerEmbed_nonneg (p : Fin K → ℝ) (k : Fin K) :
    0 ≤ hellingerEmbed p k := by
  unfold hellingerEmbed
  positivity

/-- Each simplex block `p ∈ Δ^{K-1}` maps onto the radius-2 sphere (`∑ ψ(p)_k² = 4`). -/
theorem hellingerBlock_normSq {p : Fin K → ℝ}
    (hp_nonneg : ∀ k, 0 ≤ p k) (hp_sum : ∑ k : Fin K, p k = 1) :
    ∑ k : Fin K, hellingerEmbed p k ^ 2 = 4 := by
  have hterm (k : Fin K) : hellingerEmbed p k ^ 2 = 4 * p k := by
    unfold hellingerEmbed
    rw [mul_pow, Real.sq_sqrt (hp_nonneg k)]
    norm_num
  simp_rw [hterm, ← Finset.mul_sum, hp_sum, mul_one]

/-- Concatenating `L` simplex blocks gives exact squared norm `4 L`. -/
theorem hellingerProduct_normSq {p : Fin L → Fin K → ℝ}
    (hp_nonneg : ∀ l k, 0 ≤ p l k) (hp_sum : ∀ l, ∑ k : Fin K, p l k = 1) :
    ∑ l : Fin L, ∑ k : Fin K, hellingerEmbed (p l) k ^ 2 = 4 * (L : ℝ) := by
  have hblk (l : Fin L) : ∑ k : Fin K, hellingerEmbed (p l) k ^ 2 = 4 :=
    hellingerBlock_normSq (hp_nonneg l) (hp_sum l)
  simp_rw [hblk, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- Inner product on the image equals `4` times the Bhattacharyya coefficient and lies in `[0, 4]`. -/
theorem hellinger_inner_product {p q : Fin K → ℝ}
    (hp_nonneg : ∀ k, 0 ≤ p k) (hq_nonneg : ∀ k, 0 ≤ q k)
    (hp_sum : ∑ k : Fin K, p k = 1) (hq_sum : ∑ k : Fin K, q k = 1) :
    ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k =
      4 * ∑ k : Fin K, Real.sqrt (p k * q k) ∧
    0 ≤ ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k ∧
    ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k ≤ 4 := by
  have hmul : ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k =
      4 * ∑ k : Fin K, Real.sqrt (p k * q k) := by
    have hterm (k : Fin K) :
        hellingerEmbed p k * hellingerEmbed q k = 4 * Real.sqrt (p k * q k) := by
      unfold hellingerEmbed
      rw [Real.sqrt_mul (hp_nonneg k)]
      ring
    simp_rw [hterm, ← Finset.mul_sum]
  have hnonneg : 0 ≤ ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k :=
    Finset.sum_nonneg fun k _ => mul_nonneg (hellingerEmbed_nonneg p k) (hellingerEmbed_nonneg q k)
  have hle : ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k ≤ 4 := by
    have h1 := hellingerBlock_normSq hp_nonneg hp_sum
    have h2 := hellingerBlock_normSq hq_nonneg hq_sum
    have hsq : 0 ≤ ∑ k : Fin K, (hellingerEmbed p k - hellingerEmbed q k) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hexp :
        ∑ k : Fin K, (hellingerEmbed p k - hellingerEmbed q k) ^ 2 =
          ∑ k : Fin K, hellingerEmbed p k ^ 2 +
          ∑ k : Fin K, hellingerEmbed q k ^ 2 -
          2 * ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k := by
      have hsub (k : Fin K) :
          (hellingerEmbed p k - hellingerEmbed q k) ^ 2 =
            hellingerEmbed p k ^ 2 + hellingerEmbed q k ^ 2 -
            2 * (hellingerEmbed p k * hellingerEmbed q k) := by ring
      simp_rw [hsub, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    linarith
  exact ⟨hmul, hnonneg, hle⟩

/-- Exact chordal Hellinger identity: `‖ψ(p) - ψ(q)‖₂² = 8 d_H²(p, q)`. -/
theorem hellinger_chord_sq {p q : Fin K → ℝ}
    (hp_nonneg : ∀ k, 0 ≤ p k) (hq_nonneg : ∀ k, 0 ≤ q k)
    (hp_sum : ∑ k : Fin K, p k = 1) (hq_sum : ∑ k : Fin K, q k = 1) :
    ∑ k : Fin K, (hellingerEmbed p k - hellingerEmbed q k) ^ 2 =
      8 * hellingerDistSq p q := by
  have h1 := hellingerBlock_normSq hp_nonneg hp_sum
  have h2 := hellingerBlock_normSq hq_nonneg hq_sum
  have hip := (hellinger_inner_product hp_nonneg hq_nonneg hp_sum hq_sum).1
  have hexp :
      ∑ k : Fin K, (hellingerEmbed p k - hellingerEmbed q k) ^ 2 =
        ∑ k : Fin K, hellingerEmbed p k ^ 2 +
        ∑ k : Fin K, hellingerEmbed q k ^ 2 -
        2 * ∑ k : Fin K, hellingerEmbed p k * hellingerEmbed q k := by
    have hsub (k : Fin K) :
        (hellingerEmbed p k - hellingerEmbed q k) ^ 2 =
          hellingerEmbed p k ^ 2 + hellingerEmbed q k ^ 2 -
          2 * (hellingerEmbed p k * hellingerEmbed q k) := by ring
    simp_rw [hsub, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  unfold hellingerDistSq
  linarith

/-- Local Riemannian Fisher-Rao isometry on the open simplex (`p_k > 0`):
along any tangent vectors `u, v`, the directional derivative of `ψ(p)_k = 2 √p_k` is
`Dψ_p[u]_k = u_k / √p_k`, and its ambient Euclidean inner product equals the exact
Fisher-Rao information metric `∑_k u_k v_k / p_k`. -/
theorem fisher_rao_tangent_metric {p u v : Fin K → ℝ} (hp : ∀ k, 0 < p k) :
    (∀ k, HasDerivAt (fun t : ℝ => 2 * Real.sqrt (p k + t * u k)) (u k / Real.sqrt (p k)) 0) ∧
    (∀ k, HasDerivAt (fun t : ℝ => 2 * Real.sqrt (p k + t * v k)) (v k / Real.sqrt (p k)) 0) ∧
    ∑ k : Fin K, (u k / Real.sqrt (p k)) * (v k / Real.sqrt (p k)) =
      ∑ k : Fin K, u k * v k / p k := by
  have hderiv (w : Fin K → ℝ) (k : Fin K) :
      HasDerivAt (fun t : ℝ => 2 * Real.sqrt (p k + t * w k)) (w k / Real.sqrt (p k)) 0 := by
    have hlin : HasDerivAt (fun t : ℝ => p k + t * w k) (w k) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (w k)).const_add (p k)
    have hne : p k + (0 : ℝ) * w k ≠ 0 := by simpa using (hp k).ne'
    have hsqrt : HasDerivAt (fun t : ℝ => Real.sqrt (p k + t * w k))
        (w k / (2 * Real.sqrt (p k + (0 : ℝ) * w k))) 0 :=
      hlin.sqrt hne
    have hmul := hsqrt.const_mul (2 : ℝ)
    convert hmul using 1
    have hsp : Real.sqrt (p k) ≠ 0 := (Real.sqrt_pos.mpr (hp k)).ne'
    simp only [zero_mul, add_zero]
    field_simp [hsp]
  refine ⟨hderiv u, hderiv v, Finset.sum_congr rfl fun k _ => ?_⟩
  have hsq : Real.sqrt (p k) * Real.sqrt (p k) = p k := Real.mul_self_sqrt (hp k).le
  rw [div_mul_div_comm, hsq]

theorem softmax_pos (hk : 0 < K) (a : Fin K → ℝ) (τ : ℝ) (k : Fin K) :
    0 < softmax a τ k := by
  have : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp hk
  unfold softmax
  exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty)

theorem softmax_sum_one (hk : 0 < K) (a : Fin K → ℝ) (τ : ℝ) :
    ∑ k : Fin K, softmax a τ k = 1 := by
  have : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp hk
  have hden : 0 < ∑ j : Fin K, Real.exp (a j / τ) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  unfold softmax
  rw [← Finset.sum_div, div_self hden.ne']

/-- Log-domain equivalence: `2 * exp(0.5 * log(softmax(a/τ)_k)) = 2 * sqrt(softmax(a/τ)_k)`.
Over ℝ these coincide identically; in floating point the log-domain form avoids `sqrt(0)`
backward singularities. -/
theorem hellinger_log_softmax_eq (hk : 0 < K) (a : Fin K → ℝ) (τ : ℝ) (k : Fin K) :
    2 * Real.exp ((1 / 2 : ℝ) * Real.log (softmax a τ k)) =
      hellingerEmbed (softmax a τ) k := by
  have hp : 0 < softmax a τ k := softmax_pos hk a τ k
  unfold hellingerEmbed
  congr 1
  rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hp, mul_comm]

/-- Algebraic relation to `Block-L2`: `SEM-Hellinger` equals radius-2 `Block-L2` applied to
`exp(a / (2 τ))`. -/
theorem hellinger_block_l2_exp_eq (a : Fin K → ℝ) (τ : ℝ) (k : Fin K) :
    hellingerEmbed (softmax a τ) k =
      2 * (Real.exp (a k / (2 * τ)) /
        Real.sqrt (∑ j : Fin K, Real.exp (a j / (2 * τ)) ^ 2)) := by
  have hexp_sq (j : Fin K) : Real.exp (a j / (2 * τ)) ^ 2 = Real.exp (a j / τ) := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  have hsum_eq : ∑ j : Fin K, Real.exp (a j / (2 * τ)) ^ 2 = ∑ j : Fin K, Real.exp (a j / τ) :=
    Finset.sum_congr rfl fun j _ => hexp_sq j
  have hnum : Real.sqrt (Real.exp (a k / τ)) = Real.exp (a k / (2 * τ)) := by
    rw [← hexp_sq k, Real.sqrt_sq (Real.exp_pos _).le]
  unfold hellingerEmbed softmax
  rw [Real.sqrt_div (Real.exp_pos _).le, hnum, hsum_eq]

/-- Under one-hot corner collapse (`p_k = δ_{k, c}`), the coordinate sum of `ψ(p)` is constant
equal to `2` regardless of which corner `c` is selected. -/
theorem one_hot_hellinger_sum (c : Fin K) :
    let p : Fin K → ℝ := fun k => if k = c then 1 else 0
    ∑ k : Fin K, hellingerEmbed p k = 2 := by
  intro p
  have hterm (k : Fin K) : hellingerEmbed p k = if k = c then (2 : ℝ) else 0 := by
    unfold hellingerEmbed p
    split_ifs <;> simp
  simp_rw [hterm]
  simp

/-- Corner-collapse block-sum constancy: if every sample `b` maps each of `L` blocks to a one-hot
corner, then the centered batch matrix `Zc` has zero sum across every block `l`. -/
theorem corner_collapse_block_sum_zero (choice : Fin B → Fin L → Fin K) :
    let Z : Matrix (Fin B) (Fin L × Fin K) ℝ :=
      of fun b lk => hellingerEmbed (fun k => if k = choice b lk.1 then 1 else 0) lk.2
    let Zc : Matrix (Fin B) (Fin L × Fin K) ℝ :=
      of fun b lk => Z b lk - (B : ℝ)⁻¹ * ∑ b' : Fin B, Z b' lk
    ∀ l : Fin L, ∀ b : Fin B, ∑ k : Fin K, Zc b (l, k) = 0 := by
  intro Z Zc l b
  have hrow (b' : Fin B) : ∑ k : Fin K, Z b' (l, k) = 2 := by
    simpa [Z] using one_hot_hellinger_sum (choice b' l)
  by_cases hB : B = 0
  · subst hB
    exact Fin.elim0 b
  · have hBne : (B : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hB
    simp only [Zc, of_apply, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [Finset.sum_comm]
    simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hBne]
    ring

/-- Explicit rank-drop theorem under one-hot corner collapse: for `K > 0`, the `L` disjoint
block-indicator vectors `v_l` are linearly independent in `ker(Zc)` (and `ker(Zcᵀ * Zc)`),
so rank-nullity forces `rank(Zc) ≤ L * K - L` and `rank(Zcᵀ * Zc) ≤ L * K - L`. -/
theorem corner_collapse_rank_le (choice : Fin B → Fin L → Fin K) (hk : 0 < K) :
    let Z : Matrix (Fin B) (Fin L × Fin K) ℝ :=
      of fun b lk => hellingerEmbed (fun k => if k = choice b lk.1 then 1 else 0) lk.2
    let Zc : Matrix (Fin B) (Fin L × Fin K) ℝ :=
      of fun b lk => Z b lk - (B : ℝ)⁻¹ * ∑ b' : Fin B, Z b' lk
    Zc.rank ≤ L * K - L ∧ (Zcᵀ * Zc).rank ≤ L * K - L := by
  intro Z Zc
  let k0 : Fin K := ⟨0, hk⟩
  let v : Fin L → (Fin L × Fin K → ℝ) := fun l lk => if lk.1 = l then 1 else 0
  have hv_ker : ∀ l : Fin L, v l ∈ LinearMap.ker (Matrix.mulVecLin Zc) := by
    intro l
    rw [LinearMap.mem_ker]
    ext b
    simp only [Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, v, Fintype.sum_prod_type,
      mul_ite, mul_one, mul_zero, Pi.zero_apply]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    exact corner_collapse_block_sum_zero choice l b
  have hv_indep : LinearIndependent ℝ v := by
    rw [Fintype.linearIndependent_iff]
    intro g hg l
    have hpt := congrFun hg (l, k0)
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, v,
      mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte] at hpt
    exact hpt
  let f : Fin L → LinearMap.ker (Matrix.mulVecLin Zc) := fun l => ⟨v l, hv_ker l⟩
  have hf_indep : LinearIndependent ℝ f := by
    rw [Fintype.linearIndependent_iff]
    intro g hg l
    have hval : ∑ i : Fin L, g i • v i = 0 := by
      have := congrArg Subtype.val hg
      simpa [f] using this
    exact (Fintype.linearIndependent_iff.mp hv_indep) g hval l
  have hker_ge : L ≤ Module.finrank ℝ (LinearMap.ker (Matrix.mulVecLin Zc)) := by
    simpa [Fintype.card_fin] using hf_indep.fintype_card_le_finrank
  have hrn := LinearMap.finrank_range_add_finrank_ker (Matrix.mulVecLin Zc)
  have hdom : Module.finrank ℝ (Fin L × Fin K → ℝ) = L * K := by
    simp [Fintype.card_prod, Fintype.card_fin]
  have hrank_eq : Zc.rank = Module.finrank ℝ (LinearMap.range (Matrix.mulVecLin Zc)) := by
    rw [Matrix.rank, Matrix.cRank, Module.finrank, Matrix.range_mulVecLin]
  have hrank_zc : Zc.rank ≤ L * K - L := by
    omega
  refine ⟨hrank_zc, ?_⟩
  exact (Matrix.rank_mul_le_right Zcᵀ Zc).trans hrank_zc

end StableSSL.FisherRao
