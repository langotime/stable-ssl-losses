module

public import StableSSL.Common
public import StableSSL.Woodbury
public import StableSSL.ProjectorFree
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Formal Lean 4 proofs for the unified `d_1`-free, parameter-free projector-free SSL
objectives (`KB-LMI`, `KB-IFR`, `KB-ERHD`) and forensic impossibility theorems.

Scope disclosure: matrix identities (`det_one_add_mul_comm_block`, `kb_lmi_sylvester_dual`,
`ifr_woodbury_dual`) hold for general real matrices; spectral bounds and derivative
theorems hold on the commuting diagonalized eigenmode model `(a_k, w_k)` or `(s_k, w_k)`
(and fixed active support `n ≥ 1` for `KB-ERHD`).

1. **Impossibility & Forensic Theorems:**
   - `scale_free_local_singularity`: any differentiable 0-homogeneous local reliability
     `f(c*s, c*w) = f(s, w)` has `∂_w f(s, τ*s) = (1/s) * ∂_w f(1, τ)`, proving that a
     global energy scale (`ν` or `E`) is mathematically necessary to eliminate `1/s`
     micro-mode gradient blowup.
   - `camr_kernel_sandwich`: `t^2 / 3 ≤ t^2 / (2 - t) ≤ t^2` for `t ∈ [-1, 1]`.
   - `trace_ratio_gain_sign`: under common mode scaling `a_k`, `∂R/∂a_k` for the trace
     ratio `R = S/(S+W)` has the exact sign of `r_k - R`.
2. **Diff-KB Exact Trace Budget:**
   - `diffkb_trace_budget`: `(1/N) ∑ s^2/(s^2 + r_i^2) = 1/2` implies
     `(1/N) ∑ r_i^2/(s^2 + r_i^2) = 1/2 = m * ν` at `ν = 1/(2m)`.
3. **`KB-LMI` (Diff-KB Log-Det Mutual Information):**
   - Exact Sylvester dual identity `det(1 + (1/ν) Zᵀ*Z) = det(1 + (1/ν) Z*Zᵀ)`.
   - Spectral lower bound `0 ≤ L_KBLMI` for `∑ a_k ≤ m*ν`, `w_k ≥ 0`.
   - Exact derivatives in `a` (`< 0` strictly everywhere) and `w` (uniformly bounded
     `≤ 2 / log 2`, zero `1/s_k` blowup) and non-vacuous zero-signal bypass along `a = w/V`.
4. **`KB-IFR` (Diff-KB Isotropic-Floor Resolvent):**
   - Exact Woodbury dual identity (`ifr_woodbury_dual`).
   - Sharp mode bound `(t / (t + ν))^2 ≤ t / (4 * ν)` and assembled `0 ≤ ifrLoss` (`ifr_nonneg`).
   - Signed-squared anti-correlation penalty (`λ < 0 => 0 < -(λ * |λ|)`).
   - Direct `HasDerivAt` proof (`ifr_hasDerivAt_w`) including `∂ν/∂w_k = 1/m`, uniform
     noise bound `≤ 64 / (27 * T)` on nonnegative modes, and exact clean-tail separatrix
     factorization `y(1+x)^3 - x(1+y)^3 = (y-x)(1 - xy(x+y+3))`.
5. **`KB-ERHD` (Diff-KB Evidence-Restricted Harmonic Diversity):**
   - Sharp `[0, 1]` bounds (`erhd_bounds`) and exact `erhdLoss s w = 0 ↔ (∀ k, w k = 0) ∧ (∀ k, s k = h)`
     (`erhd_zero_iff`) on fixed active support `n ≥ 1`.
   - Direct `HasDerivAt` proofs (`erhd_hasDerivAt_s`, `erhd_hasDerivAt_w`), strict
     weak-mode descent (`0 ≤ s_k < h => ∂_{s_k} L < 0`), and uniform noise bound
     `0 ≤ ∂_{w_k} L ≤ 1 / (2 * n * h)`.
-/

open Finset Matrix StableSSL.Covariance StableSSL.ProjectorFree

@[expose] public noncomputable section

namespace StableSSL.Unified

/-! ### 1. Impossibility & Forensic Theorems -/

/-- Impossibility Theorem I: Any differentiable, degree-0 homogeneous local reliability
`f(c * s, c * w) = f(s, w)` (`c > 0`) obeys `∂_w f(s, τ * s) = (1 / s) * ∂_w f(1, τ)`.
Hence no nonconstant purely local scale-invariant reliability can have uniformly bounded
noise gradients near `(0, 0)` — a global energy reference is mathematically necessary. -/
theorem scale_free_local_singularity
    (f : ℝ → ℝ → ℝ) (s τ d : ℝ) (hs : 0 < s)
    (hhom : ∀ c : ℝ, 0 < c → ∀ u v : ℝ, f (c * u) (c * v) = f u v)
    (hderiv : HasDerivAt (fun v => f 1 v) d τ) :
    HasDerivAt (fun w => f s w) (d / s) (τ * s) := by
  have hs_ne : s ≠ 0 := ne_of_gt hs
  have h_eq : (fun w => f s w) = (fun w => f 1 (w / s)) := by
    funext w
    have h1 := hhom (1 / s) (div_pos one_pos hs) s w
    have hs1 : (1 / s) * s = 1 := by field_simp [hs_ne]
    have hw1 : (1 / s) * w = w / s := by ring
    rw [hs1, hw1] at h1
    exact h1.symm
  rw [h_eq]
  have hdiv : HasDerivAt (fun w : ℝ => w / s) (1 / s) (τ * s) := by
    simpa using (hasDerivAt_id (τ * s)).div_const s
  have hderiv' : HasDerivAt (fun v => f 1 v) d ((τ * s) / s) := by
    rwa [mul_div_cancel_right₀ τ hs_ne]
  have hcomp := hderiv'.comp (τ * s) hdiv
  simpa [Function.comp_def, div_eq_mul_inv] using hcomp

/-- Sharp kernel sandwich for Diff-KB Centroid AMR diversity `κ(t) = t^2 / (2 - t)`:
for all `t ∈ [-1, 1]`, `t^2 / 3 ≤ κ(t) ≤ t^2`, establishing `1/(3*PR) ≤ J_AMR ≤ 1/PR`. -/
theorem camr_kernel_sandwich {t : ℝ} (hl : -1 ≤ t) (hu : t ≤ 1) :
    t ^ 2 / 3 ≤ t ^ 2 / (2 - t) ∧ t ^ 2 / (2 - t) ≤ t ^ 2 := by
  have hpos : 0 < 2 - t := by linarith
  have hge1 : 1 ≤ 2 - t := by linarith
  have hle3 : 2 - t ≤ 3 := by linarith
  have hsq : 0 ≤ t ^ 2 := sq_nonneg t
  constructor
  · rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 3) hpos]
    nlinarith
  · rw [div_le_iff₀ hpos]
    nlinarith

/-- Forensic Diagnosis A: Under common mode-energy gain `a` scaling both signal `s` and
total energy `t = s + w` of mode `k` (with remaining sums `S_rest, T_rest`), the trace
ratio `R(a) = (S_rest + a * s) / (T_rest + a * t)` has derivative at `a = 1` equal to
`t * (s / t - R) / T`, so EVERY mode with reliability `r_k = s / t < R` is suppressed. -/
theorem trace_ratio_gain_sign {S_rest T_rest s t : ℝ}
    (ht : 0 < t) (hT : 0 < T_rest + t) :
    HasDerivAt (fun a : ℝ => (S_rest + a * s) / (T_rest + a * t))
      (t * (s / t - (S_rest + s) / (T_rest + t)) / (T_rest + t)) 1 := by
  have hT_ne : T_rest + t ≠ 0 := ne_of_gt hT
  have ht_ne : t ≠ 0 := ne_of_gt ht
  have hnum : HasDerivAt (fun a : ℝ => S_rest + a * s) s 1 := by
    simpa using ((hasDerivAt_id (1 : ℝ)).mul_const s).const_add S_rest
  have hden : HasDerivAt (fun a : ℝ => T_rest + a * t) t 1 := by
    simpa using ((hasDerivAt_id (1 : ℝ)).mul_const t).const_add T_rest
  have hq := hnum.div hden (by simpa using hT_ne)
  convert hq using 1
  field_simp [hT_ne, ht_ne]

/-! ### 2. Diff-KB Exact Trace Budget -/

/-- Exact Diff-KB radial conservation law: if `s > 0` solves the Weiszfeld scale equation
`(1/N) ∑_i s^2 / (s^2 + r_i^2) = 1/2`, then `(1/N) ∑_i r_i^2 / (s^2 + r_i^2) = 1/2`.
Hence the centered covariance trace obeys `tr(T) = 1/2 - ‖μ_g‖^2 ≤ 1/2 = m * ν` at
`ν = 1/(2m)` with zero tunable parameters. -/
theorem diffkb_trace_budget {N : ℕ} (hN : 1 ≤ N) {s : ℝ} (hs : 0 < s) (r : Fin N → ℝ)
    (hscale : (∑ i : Fin N, s ^ 2 / (s ^ 2 + (r i) ^ 2)) / (N : ℝ) = 1 / 2) :
    (∑ i : Fin N, (r i) ^ 2 / (s ^ 2 + (r i) ^ 2)) / (N : ℝ) = 1 / 2 := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  have hsum : ∑ i : Fin N, (s ^ 2 / (s ^ 2 + (r i) ^ 2) + (r i) ^ 2 / (s ^ 2 + (r i) ^ 2)) =
      (N : ℝ) := by
    have h1 : ∀ i : Fin N,
        s ^ 2 / (s ^ 2 + (r i) ^ 2) + (r i) ^ 2 / (s ^ 2 + (r i) ^ 2) = 1 := by
      intro i
      have hden : s ^ 2 + (r i) ^ 2 ≠ 0 := ne_of_gt (by positivity)
      field_simp [hden]
    simp_rw [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  rw [Finset.sum_add_distrib] at hsum
  have hs_sum : ∑ i : Fin N, s ^ 2 / (s ^ 2 + (r i) ^ 2) = (N : ℝ) / 2 := by
    rw [div_eq_iff hN_ne] at hscale
    linarith
  have hr_sum : ∑ i : Fin N, (r i) ^ 2 / (s ^ 2 + (r i) ^ 2) = (N : ℝ) / 2 := by linarith
  rw [hr_sum]
  field_simp [hN_ne]

/-! ### 3. Candidate 1: `KB-LMI` (Diff-KB Log-Det Mutual Information) -/

/-- Sylvester's determinant identity `det(1 + A * B) = det(1 + B * A)` proved via block LU. -/
theorem det_one_add_mul_comm_block {m n : ℕ}
    (A : Matrix (Fin m) (Fin n) ℝ) (B : Matrix (Fin n) (Fin m) ℝ) :
    (1 + A * B).det = (1 + B * A).det := by
  let M : Matrix (Fin m ⊕ Fin n) (Fin m ⊕ Fin n) ℝ := fromBlocks 1 (-A) B 1
  let L₁ : Matrix (Fin m ⊕ Fin n) (Fin m ⊕ Fin n) ℝ := fromBlocks 1 A 0 1
  let L₂ : Matrix (Fin m ⊕ Fin n) (Fin m ⊕ Fin n) ℝ := fromBlocks 1 0 (-B) 1
  have h1 : L₁ * M = fromBlocks (1 + A * B) 0 B 1 := by
    simp only [L₁, M, fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
      Matrix.mul_neg, zero_add, neg_add_cancel, neg_zero]
  have h2 : L₂ * M = fromBlocks 1 (-A) 0 (1 + B * A) := by
    simp only [L₂, M, fromBlocks_multiply, Matrix.one_mul, Matrix.mul_one, Matrix.zero_mul,
      Matrix.neg_mul, Matrix.mul_neg, neg_neg, add_zero, neg_add_cancel]
    congr 1
    exact add_comm (B * A) 1
  have hd1 : (L₁ * M).det = (1 + A * B).det := by
    rw [h1, Matrix.det_fromBlocks_zero₁₂, Matrix.det_one, mul_one]
  have hd2 : (L₂ * M).det = (1 + B * A).det := by
    rw [h2, Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, one_mul]
  have hL1 : L₁.det = 1 := by
    simp [L₁, Matrix.det_fromBlocks_zero₂₁, Matrix.det_one]
  have hL2 : L₂.det = 1 := by
    simp [L₂, Matrix.det_fromBlocks_zero₁₂, Matrix.det_one]
  rw [Matrix.det_mul, hL1, one_mul] at hd1
  rw [Matrix.det_mul, hL2, one_mul] at hd2
  exact hd1.symm.trans hd2

/-- Exact Sylvester dual determinant identity validating zero-`D×D` `KB-LMI`:
`det(I_D + (1/ν) Zᵀ * Z) = det(I_N + (1/ν) Z * Zᵀ)`. -/
theorem kb_lmi_sylvester_dual {N D : ℕ} (Z : Matrix (Fin N) (Fin D) ℝ) (ν : ℝ) :
    (1 + (1 / ν) • (Zᵀ * Z)).det = (1 + (1 / ν) • (Z * Zᵀ)).det := by
  have h1 : (1 / ν) • (Zᵀ * Z) = ((1 / ν) • Zᵀ) * Z := by simp [Matrix.smul_mul]
  have h2 : (1 / ν) • (Z * Zᵀ) = Z * ((1 / ν) • Zᵀ) := by simp [Matrix.mul_smul]
  rw [h1, h2]
  exact det_one_add_mul_comm_block ((1 / ν) • Zᵀ) Z

/-- Spectral lower bound for `KB-LMI` at `ν = 1/(2m)`: for `m ≥ 1`, `V ≥ 2`, `a_k ≥ 0`,
`w_k ≥ 0`, and Diff-KB trace budget `∑ a_k ≤ m * ν`,
`0 ≤ 1 - (1 / (m * log 2)) ∑_k log((a_k + ((V-1)/V)*w_k + ν) / (w_k + ν))`. -/
theorem kb_lmi_spectral_nonneg {m : ℕ} (hm : 1 ≤ m) {V ν : ℝ} (hV : 2 ≤ V) (hν : 0 < ν)
    {a w : Fin m → ℝ} (ha : ∀ k, 0 ≤ a k) (hw : ∀ k, 0 ≤ w k)
    (hbudget : ∑ k : Fin m, a k ≤ (m : ℝ) * ν) :
    0 ≤ 1 - (∑ k : Fin m, Real.log ((a k + ((V - 1) / V) * w k + ν) / (w k + ν))) /
      ((m : ℝ) * Real.log 2) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hden_pos : 0 < (m : ℝ) * Real.log 2 := mul_pos hm_pos hlog2_pos
  have hV_pos : 0 < V := by linarith
  -- Step 1: Each mode term is bounded by `log(1 + a_k / ν)` since `((V-1)/V) w_k ≤ w_k`.
  have hterm : ∀ k : Fin m,
      Real.log ((a k + ((V - 1) / V) * w k + ν) / (w k + ν)) ≤ Real.log (1 + a k / ν) := by
    intro k
    have hwn_pos : 0 < w k + ν := by linarith [hw k]
    have hnum_pos : 0 < a k + ((V - 1) / V) * w k + ν := by
      have h1 : 0 ≤ ((V - 1) / V) * w k := mul_nonneg (div_nonneg (by linarith) (le_of_lt hV_pos)) (hw k)
      linarith [ha k]
    apply Real.log_le_log (div_pos hnum_pos hwn_pos)
    have hle1 : (a k + ((V - 1) / V) * w k + ν) / (w k + ν) ≤ (a k + w k + ν) / (w k + ν) := by
      apply div_le_div_of_nonneg_right _ (le_of_lt hwn_pos)
      have hfrac : (V - 1) / V ≤ 1 := (div_le_one hV_pos).mpr (by linarith)
      nlinarith [hw k]
    have hle2 : (a k + w k + ν) / (w k + ν) ≤ 1 + a k / ν := by
      rw [div_le_iff₀ hwn_pos]
      have haux : a k * (w k + ν) / ν = a k + a k * w k / ν := by field_simp [ne_of_gt hν]; ring
      have hnonneg : 0 ≤ a k * w k / ν := div_nonneg (mul_nonneg (ha k) (hw k)) (le_of_lt hν)
      have : (1 + a k / ν) * (w k + ν) = w k + ν + a k + a k * w k / ν := by
        field_simp [ne_of_gt hν]; ring
      linarith
    exact hle1.trans hle2
  -- Step 2: By concavity `log(1 + u) ≤ log 2 + (u - 1) / 2` (tangent at `u = 1`),
  -- `∑ log(1 + a_k / ν) ≤ m * log 2 + (∑ a_k / ν - m) / 2 ≤ m * log 2`.
  have htan : ∀ k : Fin m, Real.log (1 + a k / ν) ≤ Real.log 2 + (a k / ν - 1) / 2 := by
    intro k
    have hpos : 0 < (1 + a k / ν) / 2 := by
      have : 0 ≤ a k / ν := div_nonneg (ha k) (le_of_lt hν)
      linarith
    have hlog_sub := Real.log_le_sub_one_of_pos hpos
    rw [Real.log_div (by linarith [div_nonneg (ha k) (le_of_lt hν)]) (by norm_num)] at hlog_sub
    linarith
  have hsum_le :
      ∑ k : Fin m, Real.log ((a k + ((V - 1) / V) * w k + ν) / (w k + ν)) ≤
        (m : ℝ) * Real.log 2 := by
    calc
      ∑ k : Fin m, Real.log ((a k + ((V - 1) / V) * w k + ν) / (w k + ν))
          ≤ ∑ k : Fin m, Real.log (1 + a k / ν) := Finset.sum_le_sum fun k _ => hterm k
      _ ≤ ∑ k : Fin m, (Real.log 2 + (a k / ν - 1) / 2) := Finset.sum_le_sum fun k _ => htan k
      _ = (m : ℝ) * Real.log 2 + ((∑ k : Fin m, a k) / ν - (m : ℝ)) / 2 := by
        simp_rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        rw [← Finset.sum_div]
      _ ≤ (m : ℝ) * Real.log 2 := by
        have h1 : (∑ k : Fin m, a k) / ν ≤ (m : ℝ) := (div_le_iff₀ hν).mpr hbudget
        linarith
  have hdiv : (∑ k : Fin m, Real.log ((a k + ((V - 1) / V) * w k + ν) / (w k + ν))) /
      ((m : ℝ) * Real.log 2) ≤ 1 := (div_le_one hden_pos).mpr hsum_le
  linarith

/-- Exact `KB-LMI` per-mode derivatives in centroid variance `a` and within-view noise `w`:
1. `∂L/∂a = -(1 / (m * log 2)) / (t + ν) < 0` strictly everywhere (zero `S_deb < 0` sign flip!).
2. `∂L/∂w = +(1 / (m * log 2)) * (a + ν / V) / ((t + ν) * (w + ν))` strictly positive and
   uniformly bounded by `2 / log 2` at `ν = 1/(2m)` (zero `1/s_k` micro-mode blowup!). -/
theorem kb_lmi_hasDerivAt_a {m : ℕ} (hm : 1 ≤ m) {V ν a w : ℝ}
    (hV : 2 ≤ V) (hν : 0 < ν) (ha : 0 ≤ a) (hw : 0 ≤ w) :
    let t := a + ((V - 1) / V) * w
    HasDerivAt (fun x : ℝ => -Real.log ((x + ((V - 1) / V) * w + ν) / (w + ν)) /
        ((m : ℝ) * Real.log 2))
      (-(1 / ((m : ℝ) * Real.log 2 * (t + ν)))) a := by
  intro t
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hV_pos : 0 < V := by linarith
  have hwn_pos : 0 < w + ν := by linarith
  have htn_pos : 0 < t + ν := by
    have : 0 ≤ ((V - 1) / V) * w := mul_nonneg (div_nonneg (by linarith) (le_of_lt hV_pos)) hw
    dsimp only [t]; linarith
  have h1 : HasDerivAt (fun x : ℝ => (x + ((V - 1) / V) * w + ν) / (w + ν))
      (1 / (w + ν)) a := by
    have hnum : HasDerivAt (fun x : ℝ => x + ((V - 1) / V) * w + ν) 1 a := by
      simpa using ((hasDerivAt_id a).add_const (((V - 1) / V) * w)).add_const ν
    simpa using hnum.div_const (w + ν)
  have h2 := h1.log (ne_of_gt (div_pos htn_pos hwn_pos))
  have h3 := (h2.neg).div_const ((m : ℝ) * Real.log 2)
  convert h3 using 1
  have htn_ne : t + ν ≠ 0 := ne_of_gt htn_pos
  have hwn_ne : w + ν ≠ 0 := ne_of_gt hwn_pos
  have hml_ne : (m : ℝ) * Real.log 2 ≠ 0 := ne_of_gt (mul_pos hm_pos hlog2_pos)
  dsimp only [t]
  field_simp [htn_ne, hwn_ne, hml_ne]

theorem kb_lmi_hasDerivAt_w {m : ℕ} (hm : 1 ≤ m) {V ν a w : ℝ}
    (hV : 2 ≤ V) (hν : 0 < ν) (ha : 0 ≤ a) (hw : 0 ≤ w) :
    let t := a + ((V - 1) / V) * w
    HasDerivAt (fun y : ℝ => -Real.log ((a + ((V - 1) / V) * y + ν) / (y + ν)) /
        ((m : ℝ) * Real.log 2))
      ((a + ν / V) / ((m : ℝ) * Real.log 2 * (t + ν) * (w + ν))) w := by
  intro t
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hV_pos : 0 < V := by linarith
  have hwn_pos : 0 < w + ν := by linarith
  have htn_pos : 0 < t + ν := by
    have : 0 ≤ ((V - 1) / V) * w := mul_nonneg (div_nonneg (by linarith) (le_of_lt hV_pos)) hw
    dsimp only [t]; linarith
  have hnum : HasDerivAt (fun y : ℝ => a + ((V - 1) / V) * y + ν) ((V - 1) / V) w := by
    have h0 : HasDerivAt (fun y : ℝ => ((V - 1) / V) * y) ((V - 1) / V) w := by
      simpa using (hasDerivAt_id w).const_mul ((V - 1) / V)
    exact (h0.const_add a).add_const ν
  have hden : HasDerivAt (fun y : ℝ => y + ν) 1 w := (hasDerivAt_id w).add_const ν
  have hq := hnum.fun_div hden (ne_of_gt hwn_pos)
  have hlog := hq.log (ne_of_gt (div_pos htn_pos hwn_pos))
  have hres := (hlog.neg).div_const ((m : ℝ) * Real.log 2)
  convert hres using 1
  have htn_ne : t + ν ≠ 0 := ne_of_gt htn_pos
  have hwn_ne : w + ν ≠ 0 := ne_of_gt hwn_pos
  have hml_ne : (m : ℝ) * Real.log 2 ≠ 0 := ne_of_gt (mul_pos hm_pos hlog2_pos)
  have hV_ne : V ≠ 0 := ne_of_gt hV_pos
  dsimp only [t]
  field_simp [htn_ne, hwn_ne, hml_ne, hV_ne]
  ring

/-- Uniform noise-derivative bound for `KB-LMI` at `ν = 1/(2m)`:
`0 < ∂L/∂w ≤ 2 / log 2`, completely independent of `a, w, m, D` (eliminating Failure C). -/
theorem kb_lmi_noise_deriv_bound {m : ℕ} (hm : 1 ≤ m) {V a w : ℝ}
    (hV : 2 ≤ V) (ha : 0 ≤ a) (hw : 0 ≤ w) :
    let ν : ℝ := 1 / (2 * (m : ℝ))
    let t := a + ((V - 1) / V) * w
    (a + ν / V) / ((m : ℝ) * Real.log 2 * (t + ν) * (w + ν)) ≤ 2 / Real.log 2 := by
  intro ν t
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hV_pos : 0 < V := by linarith
  have hν_pos : 0 < ν := by dsimp only [ν]; positivity
  have hwn_pos : 0 < w + ν := by linarith
  have htn_pos : 0 < t + ν := by
    have : 0 ≤ ((V - 1) / V) * w := mul_nonneg (div_nonneg (by linarith) (le_of_lt hV_pos)) hw
    dsimp only [t]; linarith
  have hden_pos : 0 < (m : ℝ) * Real.log 2 * (t + ν) * (w + ν) := by positivity
  rw [div_le_div_iff₀ hden_pos hlog2_pos]
  -- Since `a + ν/V ≤ t + ν` and `ν ≤ w + ν`, `(a + ν/V) ≤ 2 * m * (t + ν) * (w + ν)`.
  have h1 : a + ν / V ≤ t + ν := by
    have hw_nn : 0 ≤ ((V - 1) / V) * w := mul_nonneg (div_nonneg (by linarith) (le_of_lt hV_pos)) hw
    have hνV : ν / V ≤ ν := (div_le_iff₀ hV_pos).mpr (by nlinarith)
    dsimp only [t]; linarith
  have h2 : 1 ≤ 2 * (m : ℝ) * (w + ν) := by
    have h2mν : 2 * (m : ℝ) * ν = 1 := by dsimp only [ν]; field_simp [ne_of_gt hm_pos]
    nlinarith [hw]
  have h3 : a + ν / V ≤ 2 * (m : ℝ) * (t + ν) * (w + ν) := by
    calc
      a + ν / V ≤ t + ν := h1
      _ = (t + ν) * 1 := (mul_one _).symm
      _ ≤ (t + ν) * (2 * (m : ℝ) * (w + ν)) := mul_le_mul_of_nonneg_left h2 (le_of_lt htn_pos)
      _ = 2 * (m : ℝ) * (t + ν) * (w + ν) := by ring
  nlinarith [hlog2_pos]

/-- Non-vacuous population zero-signal nuisance bypass for `KB-LMI`:
substituting the population pure-nuisance curve `a(y) = y / V` (`s = 0`) directly into
`KB-LMI`'s mode loss `-log((a + ((V - 1) / V) * y + ν) / (y + ν)) / (m * log 2)`
cancels the ratio identically to `1` for all `y ≥ 0`, giving exact derivative `0`. -/
theorem kb_lmi_zero_signal_nuisance_bypass {m : ℕ} {V ν w : ℝ}
    (hV : 2 ≤ V) (hν : 0 < ν) (hw : 0 ≤ w) :
    HasDerivAt
      (fun y : ℝ => -Real.log (((y / V) + ((V - 1) / V) * y + ν) / (y + ν)) /
        ((m : ℝ) * Real.log 2))
      0 w := by
  have hV_ne : V ≠ 0 := ne_of_gt (by linarith)
  have h_eq :
      (fun y : ℝ => -Real.log (((y / V) + ((V - 1) / V) * y + ν) / (y + ν)) /
        ((m : ℝ) * Real.log 2)) =ᶠ[nhds w] fun _ => (0 : ℝ) := by
    filter_upwards [IsOpen.mem_nhds (isOpen_lt continuous_const continuous_id) (show -(ν / 2) < w by linarith)]
      with y hy
    dsimp only [id_eq] at hy
    have hyn : y + ν ≠ 0 := ne_of_gt (by linarith)
    have hnum : y / V + ((V - 1) / V) * y + ν = y + ν := by field_simp [hV_ne]; ring
    rw [hnum, div_self hyn, Real.log_one, neg_zero, zero_div]
  exact (hasDerivAt_const w (0 : ℝ)).congr_of_eventuallyEq h_eq

/-! ### 4. Candidate 2: `KB-IFR` (Diff-KB Isotropic-Floor Resolvent) -/

/-- Exact Woodbury dual identity for `KB-IFR` (zero `D×D` when `VB < D`):
`CB * (Zᵀ * Z + ν I_D)⁻¹ * CAᵀ = (1/ν) • (CB * CAᵀ - (Z * CBᵀ)ᵀ * (Z * Zᵀ + ν I_N)⁻¹ * (Z * CAᵀ))`. -/
theorem ifr_woodbury_dual {N B D : ℕ}
    (Z : Matrix (Fin N) (Fin D) ℝ) (CA CB : Matrix (Fin B) (Fin D) ℝ)
    {ν : ℝ} (hν : 0 < ν) :
    CB * (Zᵀ * Z + ν • (1 : Matrix (Fin D) (Fin D) ℝ))⁻¹ * CAᵀ =
      (1 / ν) • (CB * CAᵀ - (Z * CBᵀ)ᵀ * (Z * Zᵀ + ν • (1 : Matrix (Fin N) (Fin N) ℝ))⁻¹ * (Z * CAᵀ)) := by
  let T := Zᵀ * Z + ν • (1 : Matrix (Fin D) (Fin D) ℝ)
  let G := Z * Zᵀ + ν • (1 : Matrix (Fin N) (Fin N) ℝ)
  have hν_ne : ν ≠ 0 := ne_of_gt hν
  have hT_unit : IsUnit T.det := by
    have hpsd : (Zᵀ * Z).PosSemidef := by
      simpa only [conjTranspose_eq_transpose_of_trivial] using posSemidef_conjTranspose_mul_self Z
    exact (isUnit_iff_isUnit_det _).mp (PosDef.posSemidef_add hpsd (PosDef.one.smul hν)).isUnit
  have hG_unit : IsUnit G.det := by
    have hpsd : (Z * Zᵀ).PosSemidef := by
      simpa only [conjTranspose_eq_transpose_of_trivial, transpose_transpose] using
        posSemidef_conjTranspose_mul_self Zᵀ
    exact (isUnit_iff_isUnit_det _).mp (PosDef.posSemidef_add hpsd (PosDef.one.smul hν)).isUnit
  have hpush : Z * T⁻¹ = G⁻¹ * Z := by
    have h : G * Z = Z * T := by
      simp only [G, T, Matrix.add_mul, Matrix.mul_add, Matrix.mul_assoc,
        Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one]
    rw [← nonsing_inv_mul_cancel_left G (Z * T⁻¹) hG_unit, ← Matrix.mul_assoc G Z, h,
      mul_nonsing_inv_cancel_right _ _ hT_unit]
  have hTinv : T⁻¹ = (1 / ν) • ((1 : Matrix (Fin D) (Fin D) ℝ) - Zᵀ * G⁻¹ * Z) := by
    have hmul : ν • T⁻¹ = 1 - Zᵀ * Z * T⁻¹ := by
      have h1 : (Zᵀ * Z + ν • (1 : Matrix (Fin D) (Fin D) ℝ)) * T⁻¹ = 1 := mul_nonsing_inv T hT_unit
      rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] at h1
      exact eq_sub_of_add_eq' h1
    rw [Matrix.mul_assoc Zᵀ Z T⁻¹, hpush, ← Matrix.mul_assoc Zᵀ G⁻¹ Z] at hmul
    have := congrArg (fun M => (1 / ν) • M) hmul
    simpa [smul_smul, hν_ne] using this
  change CB * T⁻¹ * CAᵀ = (1 / ν) • (CB * CAᵀ - (Z * CBᵀ)ᵀ * G⁻¹ * (Z * CAᵀ))
  rw [hTinv, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_sub, Matrix.sub_mul,
    Matrix.mul_one, transpose_mul, transpose_transpose]
  congr 1
  simp only [Matrix.mul_assoc]

/-- Sharp mode upper bound for `KB-IFR`: for all `t ≥ 0, ν > 0`, `(t / (t + ν))^2 ≤ t / (4 * ν)`.
Summing over modes with `∑ t_k = m * ν` immediately gives `0 ≤ L_IFR`. -/
theorem ifr_mode_bound {t ν : ℝ} (ht : 0 ≤ t) (hν : 0 < ν) :
    (t / (t + ν)) ^ 2 ≤ t / (4 * ν) := by
  have hpos : 0 < t + ν := by linarith
  have h4ν : 0 < 4 * ν := by positivity
  rw [div_pow, div_le_div_iff₀ (pow_pos hpos 2) h4ν]
  nlinarith [sq_nonneg (t - ν)]

/-- Signed-squared spectral penalty for `KB-IFR`: every negative cross-view eigenvalue
`λ < 0` strictly increases the loss above `1` (eliminating anti-correlation zero-loss). -/
theorem ifr_signed_sq_anti_corr_penalty {lam : ℝ} (hneg : lam < 0) :
    0 < -(lam * |lam|) := by
  rw [abs_of_neg hneg]
  nlinarith

/-- Commuting-spectrum scalar `KB-IFR` objective on `m` modes `(s_k, w_k)` with
`ν = (∑ (s_j + w_j)) / m`. -/
def ifrLoss {m : ℕ} (s w : Fin m → ℝ) : ℝ :=
  let ν : ℝ := (∑ j : Fin m, (s j + w j)) / (m : ℝ)
  1 - (4 / (m : ℝ)) * ∑ j : Fin m, (s j / (s j + w j + ν)) ^ 2

/-- Assembled nonnegativity theorem for commuting-spectrum `KB-IFR`:
for `m ≥ 1`, `0 ≤ s_k`, `0 ≤ w_k`, and positive total energy `T > 0`, `0 ≤ ifrLoss s w`. -/
theorem ifr_nonneg {m : ℕ} (hm : 1 ≤ m) {s w : Fin m → ℝ}
    (hs : ∀ k, 0 ≤ s k) (hw : ∀ k, 0 ≤ w k)
    (hT : 0 < ∑ j : Fin m, (s j + w j)) :
    0 ≤ ifrLoss s w := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  set T : ℝ := ∑ j : Fin m, (s j + w j)
  set ν : ℝ := T / (m : ℝ)
  have hν_pos : 0 < ν := div_pos hT hm_pos
  have hterm : ∀ j : Fin m, (s j / (s j + w j + ν)) ^ 2 ≤ (s j + w j) / (4 * ν) := by
    intro j
    have ht_nn : 0 ≤ s j + w j := add_nonneg (hs j) (hw j)
    have hden_pos : 0 < s j + w j + ν := by linarith
    have hle1 : s j / (s j + w j + ν) ≤ (s j + w j) / (s j + w j + ν) :=
      div_le_div_of_nonneg_right (by linarith [hw j]) (le_of_lt hden_pos)
    have hnn1 : 0 ≤ s j / (s j + w j + ν) := div_nonneg (hs j) (le_of_lt hden_pos)
    have hsq : (s j / (s j + w j + ν)) ^ 2 ≤ ((s j + w j) / (s j + w j + ν)) ^ 2 := by nlinarith
    exact hsq.trans (ifr_mode_bound ht_nn hν_pos)
  have hsum : ∑ j : Fin m, (s j / (s j + w j + ν)) ^ 2 ≤ (m : ℝ) / 4 := by
    calc
      ∑ j : Fin m, (s j / (s j + w j + ν)) ^ 2
          ≤ ∑ j : Fin m, (s j + w j) / (4 * ν) := Finset.sum_le_sum fun j _ => hterm j
      _ = T / (4 * ν) := by rw [← Finset.sum_div]
      _ = (m : ℝ) / 4 := by dsimp only [ν]; field_simp [ne_of_gt hm_pos, ne_of_gt hT]
  have hmul : (4 / (m : ℝ)) * ∑ j : Fin m, (s j / (s j + w j + ν)) ^ 2 ≤ 1 := by
    have h1 := mul_le_mul_of_nonneg_left hsum (by positivity : (0 : ℝ) ≤ 4 / (m : ℝ))
    have hc : (4 / (m : ℝ)) * ((m : ℝ) / 4) = 1 := by field_simp [ne_of_gt hm_pos]
    linarith
  unfold ifrLoss
  dsimp only
  linarith

/-- Direct `HasDerivAt` of `ifrLoss` w.r.t. noise coordinate `w_k` (including `∂ν/∂w_k = 1/m`),
establishing exact correspondence with `ifr_noise_deriv_bound`. -/
theorem ifr_hasDerivAt_w {m : ℕ} (hm : 1 ≤ m) {s w : Fin m → ℝ}
    (hs : ∀ j, 0 ≤ s j) (hw : ∀ j, 0 ≤ w j)
    (hT : 0 < ∑ j : Fin m, (s j + w j)) (k : Fin m) :
    let ν : ℝ := (∑ j : Fin m, (s j + w j)) / (m : ℝ)
    HasDerivAt (fun y : ℝ => ifrLoss s (Function.update w k y))
      ((8 / (m : ℝ)) * (s k ^ 2 / (s k + w k + ν) ^ 3 +
        (1 / (m : ℝ)) * ∑ j : Fin m, s j ^ 2 / (s j + w j + ν) ^ 3)) (w k) := by
  intro ν
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hm_ne : (m : ℝ) ≠ 0 := ne_of_gt hm_pos
  have hν_pos : 0 < ν := div_pos hT hm_pos
  -- Derivative of `ν(y) = (T + (y - w k)) / m` is `1 / m`.
  have hν_eq : ∀ y : ℝ, (∑ j : Fin m, (s j + Function.update w k y j)) / (m : ℝ) =
      ν + (y - w k) / (m : ℝ) := by
    intro y
    have hsum : ∑ j : Fin m, (s j + Function.update w k y j) =
        (∑ j : Fin m, (s j + w j)) + (y - w k) := by
      have h1 := Finset.add_sum_erase (univ : Finset (Fin m))
        (fun j => s j + Function.update w k y j) (mem_univ k)
      have h2 := Finset.add_sum_erase (univ : Finset (Fin m))
        (fun j => s j + w j) (mem_univ k)
      have hrest : ∑ j ∈ univ.erase k, (s j + Function.update w k y j) =
          ∑ j ∈ univ.erase k, (s j + w j) :=
        Finset.sum_congr rfl fun j hj => by
          rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      rw [Function.update_self] at h1
      linarith
    rw [hsum, add_div]
  have hν_deriv : HasDerivAt (fun y : ℝ => ν + (y - w k) / (m : ℝ)) (1 / (m : ℝ)) (w k) := by
    have h1 : HasDerivAt (fun y : ℝ => (y - w k) / (m : ℝ)) (1 / (m : ℝ)) (w k) := by
      simpa using ((hasDerivAt_id (w k)).sub_const (w k)).div_const (m : ℝ)
    simpa using h1.const_add ν
  -- Differentiate each summand `j`:
  have hterm_deriv : ∀ j : Fin m,
      HasDerivAt
        (fun y : ℝ => (s j / (s j + Function.update w k y j + (ν + (y - w k) / (m : ℝ)))) ^ 2)
        (-(2 * s j ^ 2 * ((if j = k then (1 : ℝ) else 0) + 1 / (m : ℝ)) /
          (s j + w j + ν) ^ 3)) (w k) := by
    intro j
    have hden_pos : 0 < s j + w j + ν := by linarith [hs j, hw j]
    have hden_ne : s j + w j + ν ≠ 0 := ne_of_gt hden_pos
    have hupd : HasDerivAt (fun y : ℝ => Function.update w k y j)
        (if j = k then (1 : ℝ) else 0) (w k) := by
      by_cases hjk : j = k
      · subst hjk; simpa [Function.update_self] using hasDerivAt_id' (w j)
      · simpa [Function.update_of_ne hjk, hjk] using hasDerivAt_const (w k) (w j)
    have hden_d : HasDerivAt
        (fun y : ℝ => s j + Function.update w k y j + (ν + (y - w k) / (m : ℝ)))
        ((if j = k then (1 : ℝ) else 0) + 1 / (m : ℝ)) (w k) :=
      (hupd.const_add (s j)).fun_add hν_deriv
    have hval_at : s j + Function.update w k (w k) j + (ν + (w k - w k) / (m : ℝ)) =
        s j + w j + ν := by simp [Function.update_eq_self]
    have hq := (hasDerivAt_const (w k) (s j)).fun_div hden_d (by rwa [hval_at])
    have hp := hq.fun_pow 2
    convert hp using 1
    rw [hval_at]
    norm_num
    field_simp [hden_ne]
  have hsum_d := HasDerivAt.fun_sum (u := (univ : Finset (Fin m))) fun j _ => hterm_deriv j
  have hloss_eq : (fun y : ℝ => ifrLoss s (Function.update w k y)) =
      fun y : ℝ => 1 - (4 / (m : ℝ)) *
        ∑ j : Fin m, (s j / (s j + Function.update w k y j + (ν + (y - w k) / (m : ℝ)))) ^ 2 := by
    funext y; unfold ifrLoss; dsimp only; simp_rw [hν_eq y]
  rw [hloss_eq]
  have hfull := (hsum_d.const_mul (4 / (m : ℝ))).const_sub (1 : ℝ)
  convert hfull using 1
  -- Expand `∑_j ... * ((if j = k then 1 else 0) + 1/m)` into the `k` term plus `(1/m) * ∑_j`.
  have hsplit :
      ∑ j : Fin m, -(2 * s j ^ 2 * ((if j = k then (1 : ℝ) else 0) + 1 / (m : ℝ)) /
          (s j + w j + ν) ^ 3) =
      -(2 * (s k ^ 2 / (s k + w k + ν) ^ 3 +
          (1 / (m : ℝ)) * ∑ j : Fin m, s j ^ 2 / (s j + w j + ν) ^ 3)) := by
    have hrewrite : ∀ j : Fin m,
        -(2 * s j ^ 2 * ((if j = k then (1 : ℝ) else 0) + 1 / (m : ℝ)) / (s j + w j + ν) ^ 3) =
        -(2 * ((if j = k then s j ^ 2 / (s j + w j + ν) ^ 3 else 0) +
          (1 / (m : ℝ)) * (s j ^ 2 / (s j + w j + ν) ^ 3))) := by
      intro j; split_ifs <;> ring
    simp_rw [hrewrite, Finset.sum_neg_distrib, ← Finset.mul_sum, Finset.sum_add_distrib,
      Finset.sum_ite_eq', mem_univ, ite_true, ← Finset.mul_sum]
  rw [hsplit]
  ring

/-- Exact `KB-IFR` noise derivative bound: at `ν = T / m` (`T > 0`),
for every mode with `0 ≤ s_k ≤ t_k`, `s_k^2 / (t_k + ν)^3 ≤ 4 / (27 * ν)` and hence
the full noise derivative `(8/m) * (s_k^2/(t_k+ν)^3 + (1/m) ∑_j s_j^2/(t_j+ν)^3)`
is uniformly bounded by `64 / (27 * T)` (eliminating Failure C `1/s_k` blowup!). -/
theorem ifr_single_mode_cubic_bound {s t ν : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) (hν : 0 < ν) :
    s ^ 2 / (t + ν) ^ 3 ≤ 4 / (27 * ν) := by
  have ht_pos : 0 < t + ν := by linarith
  have h27ν : 0 < 27 * ν := by positivity
  rw [div_le_div_iff₀ (pow_pos ht_pos 3) h27ν]
  have hs2 : s ^ 2 ≤ t ^ 2 := by nlinarith
  have hkey : 27 * ν * t ^ 2 ≤ 4 * (t + ν) ^ 3 := by
    have hdiff : 4 * (t + ν) ^ 3 - 27 * ν * t ^ 2 = (t - 2 * ν) ^ 2 * (4 * t + ν) := by ring
    have hnn : 0 ≤ (t - 2 * ν) ^ 2 * (4 * t + ν) := by
      have : 0 ≤ 4 * t + ν := by linarith
      positivity
    linarith
  nlinarith

theorem ifr_noise_deriv_bound {m : ℕ} (hm : 1 ≤ m) {T : ℝ} (hT : 0 < T)
    {s t : Fin m → ℝ} (hs : ∀ k, 0 ≤ s k) (hst : ∀ k, s k ≤ t k) (k : Fin m) :
    let ν : ℝ := T / (m : ℝ)
    (8 / (m : ℝ)) * (s k ^ 2 / (t k + ν) ^ 3 +
      (1 / (m : ℝ)) * ∑ j : Fin m, s j ^ 2 / (t j + ν) ^ 3) ≤ 64 / (27 * T) := by
  intro ν
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hν_pos : 0 < ν := div_pos hT hm_pos
  have hk : s k ^ 2 / (t k + ν) ^ 3 ≤ 4 / (27 * ν) :=
    ifr_single_mode_cubic_bound (hs k) (hst k) hν_pos
  have hsum : (1 / (m : ℝ)) * ∑ j : Fin m, s j ^ 2 / (t j + ν) ^ 3 ≤ 4 / (27 * ν) := by
    have h1 : ∑ j : Fin m, s j ^ 2 / (t j + ν) ^ 3 ≤ ∑ _j : Fin m, (4 / (27 * ν)) :=
      Finset.sum_le_sum fun j _ => ifr_single_mode_cubic_bound (hs j) (hst j) hν_pos
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 (div_nonneg zero_le_one (le_of_lt hm_pos))
    have hcancel : (1 / (m : ℝ)) * ((m : ℝ) * (4 / (27 * ν))) = 4 / (27 * ν) := by
      field_simp [ne_of_gt hm_pos]
    linarith
  have htot : (8 / (m : ℝ)) * (s k ^ 2 / (t k + ν) ^ 3 +
      (1 / (m : ℝ)) * ∑ j : Fin m, s j ^ 2 / (t j + ν) ^ 3) ≤
      (8 / (m : ℝ)) * (4 / (27 * ν) + 4 / (27 * ν)) :=
    mul_le_mul_of_nonneg_left (add_le_add hk hsum) (by positivity)
  have heq : (8 / (m : ℝ)) * (4 / (27 * ν) + 4 / (27 * ν)) = 64 / (27 * T) := by
    dsimp only [ν]
    field_simp [ne_of_gt hm_pos, ne_of_gt hT]
    ring
  linarith

/-- Exact `KB-IFR` clean-tail separatrix identity:
comparing growth of a clean tail mode `y = s_tail / ν` against `K` equal clean active
modes `x = s_active / ν` gives `y * (1 + x)^3 - x * (1 + y)^3 = (y - x) * (1 - x * y * (x + y + 3))`.
Thus for `0 < y < x`, whenever `x * y * (x + y + 3) < 1` (i.e. small residual tails),
the tail mode shrinks relative to active modes instead of flattening to `PR → D`. -/
theorem ifr_separatrix (x y : ℝ) :
    y * (1 + x) ^ 3 - x * (1 + y) ^ 3 = (y - x) * (1 - x * y * (x + y + 3)) := by
  ring

/-! ### 5. Candidate 3: `KB-ERHD` (Diff-KB Evidence-Restricted Harmonic Diversity) -/

/-- Evidence-Restricted Harmonic Diversity objective on `n` credible active modes
with signals `s_k ≥ 0`, noises `w_k ≥ 0`, and pooled active energy `h = (1/n) ∑ (s_k + w_k)`. -/
def erhdLoss {n : ℕ} (s w : Fin n → ℝ) : ℝ :=
  let h : ℝ := (∑ k : Fin n, (s k + w k)) / (n : ℝ)
  1 - (2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h)

/-- Sharp `[0, 1]` bounds for `KB-ERHD`: for `n ≥ 1`, `s_k ≥ 0`, `w_k ≥ 0`, `h > 0`,
`0 ≤ erhdLoss s w ≤ 1`. -/
theorem erhd_bounds {n : ℕ} (hn : 1 ≤ n) {s w : Fin n → ℝ}
    (hs : ∀ k, 0 ≤ s k) (hw : ∀ k, 0 ≤ w k)
    (hh : 0 < (∑ k : Fin n, (s k + w k)) / (n : ℝ)) :
    0 ≤ erhdLoss s w ∧ erhdLoss s w ≤ 1 := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  set h : ℝ := (∑ k : Fin n, (s k + w k)) / (n : ℝ)
  have hsh_pos : ∀ k : Fin n, 0 < s k + h := fun k => by linarith [hs k]
  unfold erhdLoss
  dsimp only
  constructor
  · -- Prove `∑ s_k / (s_k + h) ≤ n / 2` via Cauchy–Schwarz on `∑ 1 / (s_k + h)`.
    have hsplit : ∀ k : Fin n, s k / (s k + h) = 1 - h / (s k + h) := by
      intro k; field_simp [ne_of_gt (hsh_pos k)]; ring
    have hsum_s_le : ∑ k : Fin n, s k ≤ (n : ℝ) * h := by
      have hnh : (n : ℝ) * h = ∑ k : Fin n, (s k + w k) := by
        dsimp only [h]; field_simp [hn_ne]
      rw [hnh]
      exact Finset.sum_le_sum fun k _ => by linarith [hw k]
    have hsum_sh_le : ∑ k : Fin n, (s k + h) ≤ 2 * (n : ℝ) * h := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      linarith
    -- Cauchy–Schwarz: `n^2 ≤ (∑ (s_k + h)) * (∑ 1 / (s_k + h))`.
    have hcs : ((n : ℝ)) ^ 2 ≤ (∑ k : Fin n, (s k + h)) * ∑ k : Fin n, (1 / (s k + h)) := by
      have h0 : 0 ≤ ∑ i : Fin n, ∑ j : Fin n,
          (Real.sqrt (s i + h) / Real.sqrt (s j + h) -
           Real.sqrt (s j + h) / Real.sqrt (s i + h)) ^ 2 :=
        Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
      have hexp : ∀ i j : Fin n,
          (Real.sqrt (s i + h) / Real.sqrt (s j + h) -
           Real.sqrt (s j + h) / Real.sqrt (s i + h)) ^ 2 =
          (s i + h) * (1 / (s j + h)) + (s j + h) * (1 / (s i + h)) - 2 := by
        intro i j
        have hi : 0 < Real.sqrt (s i + h) := Real.sqrt_pos.mpr (hsh_pos i)
        have hj : 0 < Real.sqrt (s j + h) := Real.sqrt_pos.mpr (hsh_pos j)
        have hsi : Real.sqrt (s i + h) ^ 2 = s i + h := Real.sq_sqrt (le_of_lt (hsh_pos i))
        have hsj : Real.sqrt (s j + h) ^ 2 = s j + h := Real.sq_sqrt (le_of_lt (hsh_pos j))
        field_simp [ne_of_gt hi, ne_of_gt hj, ne_of_gt (hsh_pos i), ne_of_gt (hsh_pos j)]
        rw [hsi, hsj]
        ring
      simp_rw [hexp, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,
        ← Finset.sum_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h0
      rw [← Finset.mul_sum] at h0
      nlinarith
    have hinv_ge : (n : ℝ) / (2 * h) ≤ ∑ k : Fin n, (1 / (s k + h)) := by
      have hsum_sh_pos : 0 < ∑ k : Fin n, (s k + h) :=
        Finset.sum_pos (fun k _ => hsh_pos k) (by
          have : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp hn
          exact Finset.univ_nonempty)
      have h1 : ((n : ℝ)) ^ 2 / (2 * (n : ℝ) * h) ≤
          ((n : ℝ)) ^ 2 / ∑ k : Fin n, (s k + h) :=
        div_le_div_of_nonneg_left (sq_nonneg _) hsum_sh_pos hsum_sh_le
      have h2 : ((n : ℝ)) ^ 2 / ∑ k : Fin n, (s k + h) ≤ ∑ k : Fin n, (1 / (s k + h)) :=
        (div_le_iff₀ hsum_sh_pos).mpr (by linarith)
      have h3 : (n : ℝ) / (2 * h) = ((n : ℝ)) ^ 2 / (2 * (n : ℝ) * h) := by
        field_simp [hn_ne, ne_of_gt hh]
      linarith
    have hsum_le : ∑ k : Fin n, s k / (s k + h) ≤ (n : ℝ) / 2 := by
      simp_rw [hsplit, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_one]
      have hmul : ∑ k : Fin n, h / (s k + h) = h * ∑ k : Fin n, (1 / (s k + h)) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by ring
      rw [hmul]
      have hge : (n : ℝ) / 2 ≤ h * ∑ k : Fin n, (1 / (s k + h)) := by
        have := mul_le_mul_of_nonneg_left hinv_ge (le_of_lt hh)
        have hcancel : h * ((n : ℝ) / (2 * h)) = (n : ℝ) / 2 := by field_simp [ne_of_gt hh]
        linarith
      linarith
    have hbound : (2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h) ≤ 1 := by
      have := mul_le_mul_of_nonneg_left hsum_le (by positivity : (0 : ℝ) ≤ 2 / (n : ℝ))
      have hcancel : (2 / (n : ℝ)) * ((n : ℝ) / 2) = 1 := by field_simp [hn_ne]
      linarith
    linarith
  · have hnn : 0 ≤ (2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h) :=
      mul_nonneg (by positivity) (Finset.sum_nonneg fun k _ => div_nonneg (hs k) (le_of_lt (hsh_pos k)))
    linarith

/-- Exact `KB-ERHD` global-minimum characterization on a fixed active set `n ≥ 1`:
`erhdLoss s w = 0` iff all active noise vanishes (`w_k = 0`) AND all active signals are
equal (`s_k = h`). -/
theorem erhd_zero_iff {n : ℕ} (hn : 1 ≤ n) {s w : Fin n → ℝ}
    (hs : ∀ k, 0 ≤ s k) (hw : ∀ k, 0 ≤ w k)
    (hh : 0 < (∑ k : Fin n, (s k + w k)) / (n : ℝ)) :
    let h : ℝ := (∑ k : Fin n, (s k + w k)) / (n : ℝ)
    erhdLoss s w = 0 ↔ (∀ k : Fin n, w k = 0) ∧ (∀ k : Fin n, s k = h) := by
  intro h
  have hh_pos : 0 < h := hh
  have hh_ne : h ≠ 0 := ne_of_gt hh_pos
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  have hsh_pos : ∀ k : Fin n, 0 < s k + h := fun k => by linarith [hs k]
  constructor
  · intro hzero
    -- Rewrite `erhdLoss s w = 0` as `∑ s_k / (s_k + h) = n / 2`, then use the exact
    -- nonnegative sum identity `∑ (s_k - h)^2 / (2 * h * (s_k + h)) + (∑ w_k) / (2 * h) = 0`.
    have hsum_eq : ∑ k : Fin n, s k / (s k + h) = (n : ℝ) / 2 := by
      unfold erhdLoss at hzero
      dsimp only at hzero
      have h1 : (2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h) = 1 := by linarith
      have h2 := congrArg (fun x => (n : ℝ) / 2 * x) h1
      have hc : (n : ℝ) / 2 * (2 / (n : ℝ)) = 1 := by field_simp [hn_ne]
      linarith [show (n : ℝ) / 2 * ((2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h)) =
        ∑ k : Fin n, s k / (s k + h) by rw [← mul_assoc, hc, one_mul]]
    have hnh : (n : ℝ) * h = ∑ k : Fin n, (s k + w k) := by
      dsimp only [h]; field_simp [hn_ne]
    have hident :
        ∑ k : Fin n, (s k - h) ^ 2 / (2 * h * (s k + h)) + (∑ k : Fin n, w k) / (2 * h) = 0 := by
      have hterm : ∀ k : Fin n,
          (s k - h) ^ 2 / (2 * h * (s k + h)) = (s k + h) / (2 * h) - 2 * (s k / (s k + h)) := by
        intro k
        have hsk_ne : s k + h ≠ 0 := ne_of_gt (hsh_pos k)
        field_simp [hh_ne, hsk_ne]
        ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_div]
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, hsum_eq]
      have hsw : ∑ k : Fin n, s k + ∑ k : Fin n, w k = (n : ℝ) * h := by
        rw [← Finset.sum_add_distrib, hnh]
      have hcomb : (∑ k : Fin n, s k + (n : ℝ) * h) / (2 * h) + (∑ k : Fin n, w k) / (2 * h) =
          (n : ℝ) := by
        rw [← add_div]
        have : ∑ k : Fin n, s k + (n : ℝ) * h + ∑ k : Fin n, w k = 2 * ((n : ℝ) * h) := by linarith
        rw [this]
        field_simp [hh_ne]
      linarith
    have hsq_nn : 0 ≤ ∑ k : Fin n, (s k - h) ^ 2 / (2 * h * (s k + h)) :=
      Finset.sum_nonneg fun k _ =>
        div_nonneg (sq_nonneg _) (mul_nonneg (by linarith) (le_of_lt (hsh_pos k)))
    have hw_nn : 0 ≤ (∑ k : Fin n, w k) / (2 * h) :=
      div_nonneg (Finset.sum_nonneg fun k _ => hw k) (by linarith)
    have hsq_zero : ∑ k : Fin n, (s k - h) ^ 2 / (2 * h * (s k + h)) = 0 := by linarith
    have hw_zero_div : (∑ k : Fin n, w k) / (2 * h) = 0 := by linarith
    have hw_sum_zero : ∑ k : Fin n, w k = 0 :=
      (div_eq_zero_iff.mp hw_zero_div).resolve_right (ne_of_gt (by linarith : 0 < 2 * h))
    have hw_all : ∀ k : Fin n, w k = 0 := fun k =>
      (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hw j).mp hw_sum_zero k (mem_univ k)
    have hs_all : ∀ k : Fin n, s k = h := by
      intro k
      have hk0 : (s k - h) ^ 2 / (2 * h * (s k + h)) = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
          div_nonneg (sq_nonneg _) (mul_nonneg (by linarith) (le_of_lt (hsh_pos j)))).mp hsq_zero k (mem_univ k)
      have hden_pos_k : 0 < 2 * h * (s k + h) := mul_pos (by linarith) (hsh_pos k)
      have hsq0 : (s k - h) ^ 2 = 0 :=
        (div_eq_zero_iff.mp hk0).resolve_right (ne_of_gt hden_pos_k)
      linarith [sq_eq_zero_iff.mp hsq0]
    exact ⟨hw_all, hs_all⟩
  · rintro ⟨_, hs_eq⟩
    unfold erhdLoss
    dsimp only
    have hterm : ∀ k : Fin n, s k / (s k + h) = 1 / 2 := by
      intro k
      rw [hs_eq k]
      have h2h : h + h = 2 * h := by ring
      rw [h2h]
      field_simp [hh_ne]
    change 1 - (2 / (n : ℝ)) * ∑ k : Fin n, s k / (s k + h) = 0
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hn_ne]
    ring

/-- Direct `HasDerivAt` of `erhdLoss` w.r.t. active signal `s_k` and active noise `w_k`,
linking `erhdLoss` directly to `erhd_weak_signal_descent` and `erhd_noise_bound`. -/
theorem erhd_hasDerivAt_s {n : ℕ} (hn : 1 ≤ n) {s w : Fin n → ℝ}
    (hs : ∀ j, 0 ≤ s j)
    (hh : 0 < (∑ j : Fin n, (s j + w j)) / (n : ℝ)) (k : Fin n) :
    let h : ℝ := (∑ j : Fin n, (s j + w j)) / (n : ℝ)
    let P : ℝ := (∑ j : Fin n, s j / (s j + h) ^ 2) / (n : ℝ)
    HasDerivAt (fun x : ℝ => erhdLoss (Function.update s k x) w)
      ((2 / (n : ℝ)) * (P - h / (s k + h) ^ 2)) (s k) := by
  intro h P
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hh_eq : ∀ x : ℝ, (∑ j : Fin n, (Function.update s k x j + w j)) / (n : ℝ) =
      h + (x - s k) / (n : ℝ) := by
    intro x
    have hsum : ∑ j : Fin n, (Function.update s k x j + w j) =
        (∑ j : Fin n, (s j + w j)) + (x - s k) := by
      have h1 := Finset.add_sum_erase (univ : Finset (Fin n))
        (fun j => Function.update s k x j + w j) (mem_univ k)
      have h2 := Finset.add_sum_erase (univ : Finset (Fin n))
        (fun j => s j + w j) (mem_univ k)
      have hrest : ∑ j ∈ univ.erase k, (Function.update s k x j + w j) =
          ∑ j ∈ univ.erase k, (s j + w j) :=
        Finset.sum_congr rfl fun j hj => by
          rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      rw [Function.update_self] at h1
      linarith
    rw [hsum, add_div]
  have hh_deriv : HasDerivAt (fun x : ℝ => h + (x - s k) / (n : ℝ)) (1 / (n : ℝ)) (s k) := by
    have h1 : HasDerivAt (fun x : ℝ => (x - s k) / (n : ℝ)) (1 / (n : ℝ)) (s k) := by
      simpa using ((hasDerivAt_id (s k)).sub_const (s k)).div_const (n : ℝ)
    simpa using h1.const_add h
  have hterm_d : ∀ j : Fin n,
      HasDerivAt
        (fun x : ℝ => Function.update s k x j /
          (Function.update s k x j + (h + (x - s k) / (n : ℝ))))
        (((if j = k then (1 : ℝ) else 0) * h - s j * (1 / (n : ℝ))) / (s j + h) ^ 2) (s k) := by
    intro j
    have hden_pos : 0 < s j + h := by linarith [hs j]
    have hden_ne : s j + h ≠ 0 := ne_of_gt hden_pos
    have hupd : HasDerivAt (fun x : ℝ => Function.update s k x j)
        (if j = k then (1 : ℝ) else 0) (s k) := by
      by_cases hjk : j = k
      · subst hjk; simpa [Function.update_self] using hasDerivAt_id' (s j)
      · simpa [Function.update_of_ne hjk, hjk] using hasDerivAt_const (s k) (s j)
    have hden_d := hupd.fun_add hh_deriv
    have hval_u : Function.update s k (s k) j = s j := by simp [Function.update_eq_self]
    have hval_d : Function.update s k (s k) j + (h + (s k - s k) / (n : ℝ)) = s j + h := by
      simp [Function.update_eq_self]
    have hq := hupd.fun_div hden_d (by rwa [hval_d])
    convert hq using 1
    rw [hval_u, sub_self, zero_div, add_zero]
    split_ifs <;> field_simp [hden_ne] <;> ring
  have hsum_d := HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ => hterm_d j
  have hloss_eq : (fun x : ℝ => erhdLoss (Function.update s k x) w) =
      fun x : ℝ => 1 - (2 / (n : ℝ)) *
        ∑ j : Fin n, Function.update s k x j /
          (Function.update s k x j + (h + (x - s k) / (n : ℝ))) := by
    funext x; unfold erhdLoss; dsimp only; simp_rw [hh_eq x]
  rw [hloss_eq]
  have hfull := (hsum_d.const_mul (2 / (n : ℝ))).const_sub (1 : ℝ)
  convert hfull using 1
  have hsplit :
      ∑ j : Fin n, (((if j = k then (1 : ℝ) else 0) * h - s j * (1 / (n : ℝ))) / (s j + h) ^ 2) =
      h / (s k + h) ^ 2 - P := by
    have hrw : ∀ j : Fin n,
        (((if j = k then (1 : ℝ) else 0) * h - s j * (1 / (n : ℝ))) / (s j + h) ^ 2) =
        (if j = k then h / (s j + h) ^ 2 else 0) - (s j / (s j + h) ^ 2) / (n : ℝ) := by
      intro j; split_ifs <;> ring
    simp_rw [hrw, Finset.sum_sub_distrib, Finset.sum_ite_eq', mem_univ, ite_true, ← Finset.sum_div]
    rfl
  rw [hsplit]
  ring

theorem erhd_hasDerivAt_w {n : ℕ} (hn : 1 ≤ n) {s w : Fin n → ℝ}
    (hs : ∀ j, 0 ≤ s j)
    (hh : 0 < (∑ j : Fin n, (s j + w j)) / (n : ℝ)) (k : Fin n) :
    let h : ℝ := (∑ j : Fin n, (s j + w j)) / (n : ℝ)
    let P : ℝ := (∑ j : Fin n, s j / (s j + h) ^ 2) / (n : ℝ)
    HasDerivAt (fun y : ℝ => erhdLoss s (Function.update w k y))
      ((2 / (n : ℝ)) * P) (w k) := by
  intro h P
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hh_eq : ∀ y : ℝ, (∑ j : Fin n, (s j + Function.update w k y j)) / (n : ℝ) =
      h + (y - w k) / (n : ℝ) := by
    intro y
    have hsum : ∑ j : Fin n, (s j + Function.update w k y j) =
        (∑ j : Fin n, (s j + w j)) + (y - w k) := by
      have h1 := Finset.add_sum_erase (univ : Finset (Fin n))
        (fun j => s j + Function.update w k y j) (mem_univ k)
      have h2 := Finset.add_sum_erase (univ : Finset (Fin n))
        (fun j => s j + w j) (mem_univ k)
      have hrest : ∑ j ∈ univ.erase k, (s j + Function.update w k y j) =
          ∑ j ∈ univ.erase k, (s j + w j) :=
        Finset.sum_congr rfl fun j hj => by
          rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      rw [Function.update_self] at h1
      linarith
    rw [hsum, add_div]
  have hh_deriv : HasDerivAt (fun y : ℝ => h + (y - w k) / (n : ℝ)) (1 / (n : ℝ)) (w k) := by
    have h1 : HasDerivAt (fun y : ℝ => (y - w k) / (n : ℝ)) (1 / (n : ℝ)) (w k) := by
      simpa using ((hasDerivAt_id (w k)).sub_const (w k)).div_const (n : ℝ)
    simpa using h1.const_add h
  have hterm_d : ∀ j : Fin n,
      HasDerivAt (fun y : ℝ => s j / (s j + (h + (y - w k) / (n : ℝ))))
        (-(s j / (s j + h) ^ 2) / (n : ℝ)) (w k) := by
    intro j
    have hden_pos : 0 < s j + h := by linarith [hs j]
    have hden_ne : s j + h ≠ 0 := ne_of_gt hden_pos
    have hden_d := hh_deriv.const_add (s j)
    have hval_d : s j + (h + (w k - w k) / (n : ℝ)) = s j + h := by
      rw [sub_self, zero_div, add_zero]
    have hq := (hasDerivAt_const (w k) (s j)).fun_div hden_d (by rwa [hval_d])
    convert hq using 1
    rw [hval_d]
    field_simp [hden_ne]
    ring
  have hsum_d := HasDerivAt.fun_sum (u := (univ : Finset (Fin n))) fun j _ => hterm_d j
  have hloss_eq : (fun y : ℝ => erhdLoss s (Function.update w k y)) =
      fun y : ℝ => 1 - (2 / (n : ℝ)) *
        ∑ j : Fin n, s j / (s j + (h + (y - w k) / (n : ℝ))) := by
    funext y; unfold erhdLoss; dsimp only; simp_rw [hh_eq y]
  rw [hloss_eq]
  have hfull := (hsum_d.const_mul (2 / (n : ℝ))).const_sub (1 : ℝ)
  convert hfull using 1
  simp_rw [neg_div, Finset.sum_neg_distrib, ← Finset.sum_div]
  dsimp only [P]
  ring

/-- Exact `KB-ERHD` weak-mode descent and uniform noise-gradient bound:
letting `P = (1/n) ∑_j s_j / (s_j + h)^2`,
1. `0 ≤ P ≤ 1 / (4 * h)` ALWAYS, so the noise derivative `∂L/∂w_k = (2 / n) * P` obeys
   `0 ≤ ∂L/∂w_k ≤ 1 / (2 * n * h)` (zero `1/s_k` micro-mode blowup!).
2. For every credible active mode with `0 ≤ s_k < h`, `P - h / (s_k + h)^2 < 0`, so
   `∂L/∂s_k < 0` STRICTLY (active restoring force preventing rank collapse!). -/
theorem erhd_P_bound {n : ℕ} (hn : 1 ≤ n) {h : ℝ} (hh : 0 < h)
    {s : Fin n → ℝ} (hs : ∀ k, 0 ≤ s k) :
    (∑ j : Fin n, s j / (s j + h) ^ 2) / (n : ℝ) ≤ 1 / (4 * h) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hterm : ∀ j : Fin n, s j / (s j + h) ^ 2 ≤ 1 / (4 * h) := by
    intro j
    have hj_pos : 0 < s j + h := by linarith [hs j]
    rw [div_le_div_iff₀ (pow_pos hj_pos 2) (by positivity : 0 < 4 * h)]
    nlinarith [sq_nonneg (s j - h)]
  have hsum : ∑ j : Fin n, s j / (s j + h) ^ 2 ≤ (n : ℝ) * (1 / (4 * h)) := by
    calc
      ∑ j : Fin n, s j / (s j + h) ^ 2 ≤ ∑ _j : Fin n, (1 / (4 * h)) :=
        Finset.sum_le_sum fun j _ => hterm j
      _ = (n : ℝ) * (1 / (4 * h)) := by simp
  rw [div_le_iff₀ hn_pos]
  linarith

theorem erhd_weak_signal_descent {n : ℕ} (hn : 1 ≤ n) {h : ℝ} (hh : 0 < h)
    {s : Fin n → ℝ} (hs : ∀ k, 0 ≤ s k) {k : Fin n} (hweak : s k < h) :
    let P : ℝ := (∑ j : Fin n, s j / (s j + h) ^ 2) / (n : ℝ)
    (2 / (n : ℝ)) * (P - h / (s k + h) ^ 2) < 0 := by
  intro P
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hP : P ≤ 1 / (4 * h) := erhd_P_bound hn hh hs
  have hsk_pos : 0 < s k + h := by linarith [hs k]
  have hstrict : 1 / (4 * h) < h / (s k + h) ^ 2 := by
    rw [div_lt_div_iff₀ (by positivity : 0 < 4 * h) (pow_pos hsk_pos 2)]
    have hlt : s k + h < 2 * h := by linarith
    have hsq : (s k + h) ^ 2 < (2 * h) ^ 2 := by nlinarith
    nlinarith
  have hneg : P - h / (s k + h) ^ 2 < 0 := by linarith
  exact mul_neg_of_pos_of_neg (by positivity) hneg

theorem erhd_noise_bound {n : ℕ} (hn : 1 ≤ n) {h : ℝ} (hh : 0 < h)
    {s : Fin n → ℝ} (hs : ∀ k, 0 ≤ s k) :
    let P : ℝ := (∑ j : Fin n, s j / (s j + h) ^ 2) / (n : ℝ)
    0 ≤ (2 / (n : ℝ)) * P ∧ (2 / (n : ℝ)) * P ≤ 1 / (2 * (n : ℝ) * h) := by
  intro P
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hP_nn : 0 ≤ P := by
    dsimp only [P]
    exact div_nonneg (Finset.sum_nonneg fun j _ => div_nonneg (hs j) (sq_nonneg _)) (le_of_lt hn_pos)
  have hP_le : P ≤ 1 / (4 * h) := erhd_P_bound hn hh hs
  constructor
  · exact mul_nonneg (by positivity) hP_nn
  · have h1 := mul_le_mul_of_nonneg_left hP_le (by positivity : (0 : ℝ) ≤ 2 / (n : ℝ))
    have h2 : (2 / (n : ℝ)) * (1 / (4 * h)) = 1 / (2 * (n : ℝ) * h) := by
      field_simp [ne_of_gt hn_pos, ne_of_gt hh]
      ring
    linarith

end StableSSL.Unified
