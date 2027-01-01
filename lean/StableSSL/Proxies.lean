module

public import StableSSL.Angular
public import StableSSL.Covariance
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Formal properties of unimodal alignment proxies (arXiv:2611.02917 and spherical / covariance
generalizations): RBF double-centered kernel ceiling, tight quadratic moment bounds for CC-PR and
Angular Log-MMD, three-angle view-mismatch lower bound, infeasibility lower root, and unshrunk
covariance vs. raw similarity counterexamples. -/
open Finset Matrix Real

@[expose] public noncomputable section

namespace StableSSL.Proxies

variable {N D : ℕ}

/-! ### 1. Double-centering contraction and exact RBF kernel scale ceiling -/

/-- Uniformly weighted finite-sample double centering (V-statistic, including diagonal). -/
def doubleCenter (K : Matrix (Fin N) (Fin N) ℝ) : Matrix (Fin N) (Fin N) ℝ :=
  let r (i : Fin N) := (∑ j, K i j) / N
  let c (j : Fin N) := (∑ i, K i j) / N
  let m := (∑ i, ∑ j, K i j) / (N : ℝ) ^ 2
  Matrix.of fun i j => K i j - r i - c j + m

theorem doubleCenter_sub_const (K : Matrix (Fin N) (Fin N) ℝ) (a : ℝ) (hN : 0 < N) :
    doubleCenter (Matrix.of fun i j => K i j - a) = doubleCenter K := by
  have hn : (N : ℝ) ≠ 0 := by positivity
  ext i j
  simp only [doubleCenter, Matrix.of_apply, sum_sub_distrib, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp [hn]
  ring

/-- Double centering is a contraction in Frobenius norm (uniform V-statistic). -/
theorem doubleCenter_frobSq_le (K : Matrix (Fin N) (Fin N) ℝ) (hN : 0 < N) :
    frobSq (doubleCenter K) ≤ frobSq K := by
  have hn : (0 : ℝ) < N := by positivity
  let r (i : Fin N) := (∑ j, K i j) / N
  let c (j : Fin N) := (∑ i, K i j) / N
  let m := (∑ i, ∑ j, K i j) / (N : ℝ) ^ 2
  have hrm : (∑ i, r i) = (N : ℝ) * m := by
    simp only [r, m, ← sum_div]
    field_simp [hn.ne']
  have hcm : (∑ j, c j) = (N : ℝ) * m := by
    simp only [c, m, ← sum_div, sum_comm (s := univ) (t := univ)]
    field_simp [hn.ne']
  have hrow (i : Fin N) : (∑ j, K i j) = (N : ℝ) * r i := by
    simp only [r]; field_simp [hn.ne']
  have hcol (j : Fin N) : (∑ i, K i j) = (N : ℝ) * c j := by
    simp only [c]; field_simp [hn.ne']
  have hrc : (∑ i, (r i - m) ^ 2) ≥ 0 := sum_nonneg fun _ _ => sq_nonneg _
  have hcc : (∑ j, (c j - m) ^ 2) ≥ 0 := sum_nonneg fun _ _ => sq_nonneg _
  have hdiff :
      frobSq K - frobSq (doubleCenter K) =
        (N : ℝ) * ∑ i, (r i - m) ^ 2 + (N : ℝ) * ∑ j, (c j - m) ^ 2 + (N : ℝ) ^ 2 * m ^ 2 := by
    have hK : frobSq (doubleCenter K) =
        frobSq K - (N : ℝ) * ∑ i, r i ^ 2 - (N : ℝ) * ∑ j, c j ^ 2 + (N : ℝ) ^ 2 * m ^ 2 := by
      have hdc (i j : Fin N) : doubleCenter K i j = K i j - r i - c j + m := rfl
      unfold frobSq
      simp_rw [hdc]
      have expand (i j : Fin N) :
          (K i j - r i - c j + m) ^ 2 =
            K i j ^ 2 + r i ^ 2 + c j ^ 2 + m ^ 2 -
            2 * K i j * r i - 2 * K i j * c j + 2 * K i j * m +
            2 * r i * c j - 2 * r i * m - 2 * c j * m := by ring
      simp_rw [expand]
      simp only [sum_add_distrib, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← mul_sum, ← sum_mul]
      have h2 : (∑ i, ∑ j, 2 * K i j * c j) = 2 * (N : ℝ) * ∑ j, c j ^ 2 := by
        rw [sum_comm]
        calc
          _ = ∑ j, (2 * ∑ i, K i j) * c j :=
            sum_congr rfl fun j _ => by rw [← sum_mul, ← mul_sum]
          _ = ∑ j, (2 * ((N : ℝ) * c j)) * c j := sum_congr rfl fun j _ => by rw [hcol j]
          _ = 2 * (N : ℝ) * ∑ j, c j ^ 2 := by
            rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
      have h3 : (∑ i, ∑ j, K i j) = (N : ℝ) ^ 2 * m := by
        simp only [m]; field_simp [hn.ne']
      have hrow_sq : (∑ x, (2 * ∑ i, K x i) * r x) = 2 * (N : ℝ) * ∑ x, r x ^ 2 := by
        calc
          _ = ∑ x, (2 * ((N : ℝ) * r x)) * r x := sum_congr rfl fun x _ => by rw [hrow x]
          _ = 2 * (N : ℝ) * ∑ x, r x ^ 2 := by
            rw [mul_sum]; exact sum_congr rfl fun x _ => by ring
      rw [hrow_sq, h2, h3, hrm, hcm]
      ring
    have hr_exp : (∑ i, (r i - m) ^ 2) = (∑ i, r i ^ 2) - (N : ℝ) * m ^ 2 := by
      simp_rw [sub_sq]
      simp only [sum_add_distrib, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← mul_sum, ← sum_mul]
      rw [hrm]; ring
    have hc_exp : (∑ j, (c j - m) ^ 2) = (∑ j, c j ^ 2) - (N : ℝ) * m ^ 2 := by
      simp_rw [sub_sq]
      simp only [sum_add_distrib, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← mul_sum, ← sum_mul]
      rw [hcm]; ring
    rw [hK, hr_exp, hc_exp]
    ring
  have hnonneg : 0 ≤ frobSq K - frobSq (doubleCenter K) := by
    rw [hdiff]
    positivity
  linarith

/-- Empirical uniformly weighted kernel scale σ_X = ‖H K H‖_F / N. -/
def kernelScale (K : Matrix (Fin N) (Fin N) ℝ) : ℝ :=
  Real.sqrt (frobSq (doubleCenter K) / (N : ℝ) ^ 2)

/-- Exact kernel scale ceiling for any kernel bounded in [lo, hi]: σ_X ≤ (hi - lo) / 2. -/
theorem kernelScale_le_half_range (K : Matrix (Fin N) (Fin N) ℝ) {lo hi : ℝ}
    (hN : 0 < N) (hbound : ∀ i j, lo ≤ K i j ∧ K i j ≤ hi) :
    kernelScale K ≤ (hi - lo) / 2 := by
  have hn : (0 : ℝ) < N := by positivity
  have hlo_hi : lo ≤ hi := by
    have h0 := hbound ⟨0, hN⟩ ⟨0, hN⟩
    linarith
  let mid := (lo + hi) / 2
  let K' : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => K i j - mid
  have hsq : frobSq K' ≤ (N : ℝ) ^ 2 * ((hi - lo) / 2) ^ 2 := by
    calc
      frobSq K' = ∑ i, ∑ j, (K i j - mid) ^ 2 := rfl
      _ ≤ ∑ _i : Fin N, ∑ _j : Fin N, ((hi - lo) / 2) ^ 2 := by
        refine sum_le_sum fun i _ => sum_le_sum fun j _ => ?_
        have ⟨hl, hh⟩ := hbound i j
        have habs : |K i j - mid| ≤ (hi - lo) / 2 :=
          abs_le.mpr ⟨by dsimp only [mid]; linarith, by dsimp only [mid]; linarith⟩
        nlinarith [sq_abs (K i j - mid), abs_nonneg (K i j - mid)]
      _ = (N : ℝ) ^ 2 * ((hi - lo) / 2) ^ 2 := by
        simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  have hce : frobSq (doubleCenter K) ≤ (N : ℝ) ^ 2 * ((hi - lo) / 2) ^ 2 := by
    rw [← doubleCenter_sub_const K mid hN]
    exact (doubleCenter_frobSq_le K' hN).trans hsq
  have hdiv : frobSq (doubleCenter K) / (N : ℝ) ^ 2 ≤ ((hi - lo) / 2) ^ 2 :=
    (div_le_iff₀ (by positivity)).mpr (by linarith)
  unfold kernelScale
  exact (Real.sqrt_le_sqrt hdiv).trans_eq (Real.sqrt_sq (by linarith))

/-- Exact RBF kernel scale ceiling on the sphere:
for K(x, y) = exp(ω (x · y - 1)) with ω > 0 and ‖x‖ ≤ 1, σ_X ≤ (1 - exp(-2ω)) / 2 < 1/2. -/
theorem rbf_centered_scale_le (X : Fin N → Fin D → ℝ) {ω : ℝ} (hN : 0 < N) (hω : 0 < ω)
    (hX : ∀ i, X i ⬝ᵥ X i ≤ 1) :
    let K : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => Angular.kernel ω (X i) (X j)
    kernelScale K ≤ (1 - exp (-2 * ω)) / 2 ∧ (1 - exp (-2 * ω)) / 2 < 1 / 2 := by
  intro K
  constructor
  · exact kernelScale_le_half_range K hN fun i j =>
      Angular.kernel_bounds hω.le (hX i) (hX j)
  · have hp : 0 < exp (-2 * ω) := exp_pos _
    linarith

/-- Sharpness: balanced two-point antipodal support attains σ_X = (1 - exp(-2ω)) / 2 exactly. -/
theorem rbf_centered_scale_antipodal_attained {ω : ℝ} (hω : 0 ≤ ω) :
    let X : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 1 else -1
    let K : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j => Angular.kernel ω (X i) (X j)
    kernelScale K = (1 - exp (-2 * ω)) / 2 := by
  intro X K
  have h1 : (1 - exp (-2 * ω)) / 2 ≥ 0 := by
    have : exp (-2 * ω) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    linarith
  have hK00 : K 0 0 = 1 := by simp [K, X, Angular.kernel, dotProduct]
  have hK11 : K 1 1 = 1 := by simp [K, X, Angular.kernel, dotProduct]
  have hK01 : K 0 1 = exp (-2 * ω) := by
    simp only [K, X, Angular.kernel, dotProduct, Fin.sum_univ_one, Matrix.of_apply]
    norm_num
    ring_nf
  have hK10 : K 1 0 = exp (-2 * ω) := by
    simp only [K, X, Angular.kernel, dotProduct, Fin.sum_univ_one, Matrix.of_apply]
    norm_num
    ring_nf
  have hf : frobSq (doubleCenter K) / (2 : ℝ) ^ 2 = ((1 - exp (-2 * ω)) / 2) ^ 2 := by
    unfold frobSq doubleCenter
    simp only [Fin.sum_univ_two, Matrix.of_apply, hK00, hK11, hK01, hK10, Nat.cast_ofNat]
    ring
  unfold kernelScale
  simpa [hf] using Real.sqrt_sq h1

/-! ### 2. Tight spherical moment bounds (CC-PR & Angular Log-MMD) -/

/-- Exact Hermite-at-0 quadratic upper bound on [-1, 1]:
for ω ≥ 0 and c ∈ [-1, 1], exp(ω c) ≤ 1 + ω c + (exp ω - 1 - ω) c^2. -/
theorem exp_quad_upper {ω c : ℝ} (hω : 0 ≤ ω) (hc : |c| ≤ 1) :
    exp (ω * c) ≤ 1 + ω * c + (exp ω - 1 - ω) * c ^ 2 := by
  have hs_c : HasSum (fun n : ℕ => (ω * c) ^ n / n.factorial) (exp (ω * c)) := by
    simpa [Real.exp_eq_exp_ℝ] using NormedSpace.expSeries_div_hasSum_exp (ω * c)
  have hs_1 : HasSum (fun n : ℕ => ω ^ n / n.factorial) (exp ω) := by
    simpa [Real.exp_eq_exp_ℝ] using NormedSpace.expSeries_div_hasSum_exp ω
  have htail_c :
      HasSum (fun k : ℕ => (ω * c) ^ (k + 2) / (k + 2).factorial)
        (exp (ω * c) - (1 + ω * c)) := by
    have h2 := (hasSum_nat_add_iff' 2).mpr hs_c
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_zero, pow_one,
      Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, div_one, zero_add] at h2
    exact h2
  have htail_1 :
      HasSum (fun k : ℕ => (ω ^ (k + 2) / (k + 2).factorial) * c ^ 2)
        ((exp ω - 1 - ω) * c ^ 2) := by
    have h2 := (hasSum_nat_add_iff' 2).mpr hs_1
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, pow_zero, pow_one,
      Nat.factorial_zero, Nat.factorial_one, Nat.cast_one, div_one, zero_add] at h2
    have h2' : HasSum (fun k : ℕ => ω ^ (k + 2) / (k + 2).factorial) (exp ω - 1 - ω) := by
      simpa [sub_sub] using h2
    exact h2'.mul_right (c ^ 2)
  have hle : exp (ω * c) - (1 + ω * c) ≤ (exp ω - 1 - ω) * c ^ 2 := by
    refine hasSum_le (fun k => ?_) htail_c htail_1
    rw [mul_pow, mul_div_right_comm]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    calc
      c ^ (k + 2) ≤ |c ^ (k + 2)| := le_abs_self _
      _ = |c| ^ (k + 2) := abs_pow c (k + 2)
      _ = |c| ^ k * |c| ^ 2 := by rw [pow_add]
      _ ≤ 1 * |c| ^ 2 :=
        mul_le_mul_of_nonneg_right (pow_le_one₀ (abs_nonneg c) hc) (sq_nonneg _)
      _ = c ^ 2 := by rw [one_mul, sq_abs]
  linarith

/-- Sharp linear bound |exp(ω c) - 1| ≤ (exp ω - 1) |c| for ω ≥ 0 and |c| ≤ 1. -/
theorem exp_sub_one_abs_le {ω c : ℝ} (hω : 0 ≤ ω) (hc : |c| ≤ 1) :
    |exp (ω * c) - 1| ≤ (exp ω - 1) * |c| := by
  have hs_c : HasSum (fun n : ℕ => (ω * c) ^ n / n.factorial) (exp (ω * c)) := by
    simpa [Real.exp_eq_exp_ℝ] using NormedSpace.expSeries_div_hasSum_exp (ω * c)
  have hs_1 : HasSum (fun n : ℕ => ω ^ n / n.factorial) (exp ω) := by
    simpa [Real.exp_eq_exp_ℝ] using NormedSpace.expSeries_div_hasSum_exp ω
  have htail_c :
      HasSum (fun k : ℕ => (ω * c) ^ (k + 1) / (k + 1).factorial) (exp (ω * c) - 1) := by
    have h1 := (hasSum_nat_add_iff' 1).mpr hs_c
    simp only [Finset.sum_range_one, pow_zero, Nat.factorial_zero, Nat.cast_one, div_one] at h1
    exact h1
  have htail_1 :
      HasSum (fun k : ℕ => (ω ^ (k + 1) / (k + 1).factorial) * |c|) ((exp ω - 1) * |c|) := by
    have h1 := (hasSum_nat_add_iff' 1).mpr hs_1
    simp only [Finset.sum_range_one, pow_zero, Nat.factorial_zero, Nat.cast_one, div_one] at h1
    exact h1.mul_right |c|
  have hterm (k : ℕ) :
      |(ω * c) ^ (k + 1) / (k + 1).factorial| ≤ (ω ^ (k + 1) / (k + 1).factorial) * |c| := by
    rw [abs_div, abs_of_pos (by positivity : (0 : ℝ) < ((k + 1).factorial : ℝ)), abs_pow,
      abs_mul, abs_of_nonneg hω, mul_pow, mul_div_right_comm]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    calc
      |c| ^ (k + 1) = |c| ^ k * |c| := by rw [pow_succ]
      _ ≤ 1 * |c| := mul_le_mul_of_nonneg_right (pow_le_one₀ (abs_nonneg c) hc) (abs_nonneg c)
      _ = |c| := one_mul _
  have habs_le : ∀ k, (ω * c) ^ (k + 1) / (k + 1).factorial ≤
      (ω ^ (k + 1) / (k + 1).factorial) * |c| := fun k => (le_abs_self _).trans (hterm k)
  have hneg_le : ∀ k, -((ω * c) ^ (k + 1) / (k + 1).factorial) ≤
      (ω ^ (k + 1) / (k + 1).factorial) * |c| := fun k => (neg_le_abs _).trans (hterm k)
  exact abs_le.mpr
    ⟨by linarith [hasSum_le hneg_le htail_c.neg htail_1],
     hasSum_le habs_le htail_c htail_1⟩

/-- Direct CC-PR upper bound on independent-pair RBF similarity Ŝ_X(ω) using the
exact V-stat second moment 1/N + (N-1)/N * CCPR.m2(X) and squared mean norm ‖x̄‖². -/
theorem ccpr_independent_kernel_upper (X : Matrix (Fin N) (Fin D) ℝ) {ω : ℝ}
    (hN : 2 ≤ N) (hω : 0 ≤ ω) (hX : ∀ i, X i ⬝ᵥ X i = 1) :
    let meanSq := (∑ i, X i) ⬝ᵥ (∑ i, X i) / (N : ℝ) ^ 2
    let m2V := 1 / (N : ℝ) + ((N : ℝ) - 1) / (N : ℝ) * CCPR.m2 X
    (∑ i, ∑ j, Angular.kernel ω (X i) (X j)) / (N : ℝ) ^ 2 ≤
      exp (-ω) * (1 + ω * meanSq + (exp ω - 1 - ω) * m2V) := by
  intro meanSq m2V
  have hn : (0 : ℝ) < N := by positivity
  have hn1 : (1 : ℝ) < N := by exact_mod_cast (show 1 < N by omega)
  have hsum_dot : (∑ i, ∑ j, X i ⬝ᵥ X j) = (∑ i, X i) ⬝ᵥ (∑ i, X i) := by
    exact ((sum_dotProduct univ (fun i => X i) (∑ j, X j)).trans
      (sum_congr rfl fun i _ => dotProduct_sum (X i) univ (fun j => X j))).symm
  have hsum_sq : (∑ i, ∑ j, (X i ⬝ᵥ X j) ^ 2) / (N : ℝ) ^ 2 = m2V := by
    have q := sum_excluding_self univ (fun i j => (X i ⬝ᵥ X j) ^ 2)
    simp only [hX, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at q
    unfold m2V CCPR.m2
    rw [q]
    field_simp [hn.ne', (show (N : ℝ) - 1 ≠ 0 by linarith)]
    ring
  have hker (i j : Fin N) :
      Angular.kernel ω (X i) (X j) ≤
        exp (-ω) * (1 + ω * (X i ⬝ᵥ X j) + (exp ω - 1 - ω) * (X i ⬝ᵥ X j) ^ 2) := by
    have hdot : |X i ⬝ᵥ X j| ≤ 1 := by
      have hs := dot_sq_le_one (hX i).le (hX j).le
      exact abs_le.mpr ⟨by nlinarith, by nlinarith⟩
    have hrew : Angular.kernel ω (X i) (X j) = exp (-ω) * exp (ω * (X i ⬝ᵥ X j)) := by
      unfold Angular.kernel
      rw [← exp_add]
      congr 1
      ring
    rw [hrew]
    exact mul_le_mul_of_nonneg_left (exp_quad_upper hω hdot) (exp_pos _).le
  calc
    (∑ i, ∑ j, Angular.kernel ω (X i) (X j)) / (N : ℝ) ^ 2
      ≤ (∑ i, ∑ j, exp (-ω) * (1 + ω * (X i ⬝ᵥ X j) + (exp ω - 1 - ω) * (X i ⬝ᵥ X j) ^ 2)) /
          (N : ℝ) ^ 2 :=
        div_le_div_of_nonneg_right
          (sum_le_sum fun i _ => sum_le_sum fun j _ => hker i j) (by positivity)
    _ = exp (-ω) * (1 + ω * meanSq + (exp ω - 1 - ω) * m2V) := by
        simp only [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
          nsmul_eq_mul]
        rw [hsum_dot, ← hsum_sq]
        unfold meanSq
        field_simp [hn.ne']

/-- Direct CC-PR upper bound on centered RBF kernel scale:
σ_X ≤ (1 - exp(-ω)) √(1/N + (N-1)/N * CCPR.m2(X)), avoiding InfoNCE's log-MGF factor. -/
theorem rbf_scale_le_m2 (X : Matrix (Fin N) (Fin D) ℝ) {ω : ℝ}
    (hN : 2 ≤ N) (hω : 0 ≤ ω) (hX : ∀ i, X i ⬝ᵥ X i = 1) :
    let K : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => Angular.kernel ω (X i) (X j)
    let m2V := 1 / (N : ℝ) + ((N : ℝ) - 1) / (N : ℝ) * CCPR.m2 X
    kernelScale K ≤ (1 - exp (-ω)) * Real.sqrt m2V := by
  intro K m2V
  have hn : (0 : ℝ) < N := by positivity
  have hn1 : (1 : ℝ) < N := by exact_mod_cast (show 1 < N by omega)
  have h1e : 0 ≤ 1 - exp (-ω) := by linarith [exp_le_one_iff.mpr (show -ω ≤ 0 by linarith)]
  have hm2_nonneg : 0 ≤ m2V := by
    have hm := (CCPR.m2_bounds X hN fun i => (hX i).le).1
    unfold m2V
    positivity
  have hsum_sq : (∑ i, ∑ j, (X i ⬝ᵥ X j) ^ 2) / (N : ℝ) ^ 2 = m2V := by
    have q := sum_excluding_self univ (fun i j => (X i ⬝ᵥ X j) ^ 2)
    simp only [hX, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at q
    unfold m2V CCPR.m2
    rw [q]
    field_simp [hn.ne', (show (N : ℝ) - 1 ≠ 0 by linarith)]
    ring
  let K' : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => K i j - exp (-ω)
  have hterm (i j : Fin N) :
      (K' i j) ^ 2 ≤ (1 - exp (-ω)) ^ 2 * (X i ⬝ᵥ X j) ^ 2 := by
    have hdot : |X i ⬝ᵥ X j| ≤ 1 := by
      have hs := dot_sq_le_one (hX i).le (hX j).le
      exact abs_le.mpr ⟨by nlinarith, by nlinarith⟩
    have hrew : K' i j = exp (-ω) * (exp (ω * (X i ⬝ᵥ X j)) - 1) := by
      simp only [K', K, Matrix.of_apply, Angular.kernel]
      rw [mul_sub (exp (-ω)), mul_one, ← exp_add]
      congr 2
      ring
    have habs : |K' i j| ≤ (1 - exp (-ω)) * |X i ⬝ᵥ X j| := by
      rw [hrew, abs_mul, abs_of_pos (exp_pos (-ω))]
      have hsub := mul_le_mul_of_nonneg_left (exp_sub_one_abs_le hω hdot) (exp_pos (-ω)).le
      have hprod : exp (-ω) * (exp ω - 1) = 1 - exp (-ω) := by
        rw [mul_sub, mul_one, ← exp_add, neg_add_cancel, exp_zero]
      calc
        exp (-ω) * |exp (ω * (X i ⬝ᵥ X j)) - 1|
          ≤ exp (-ω) * ((exp ω - 1) * |X i ⬝ᵥ X j|) := hsub
        _ = (exp (-ω) * (exp ω - 1)) * |X i ⬝ᵥ X j| := by ring
        _ = (1 - exp (-ω)) * |X i ⬝ᵥ X j| := by rw [hprod]
    nlinarith [sq_abs (K' i j), sq_abs (X i ⬝ᵥ X j), abs_nonneg (K' i j),
      mul_nonneg h1e (abs_nonneg (X i ⬝ᵥ X j))]
  have hf : frobSq (doubleCenter K) / (N : ℝ) ^ 2 ≤ (1 - exp (-ω)) ^ 2 * m2V := by
    rw [← doubleCenter_sub_const K (exp (-ω)) (by omega)]
    calc
      frobSq (doubleCenter K') / (N : ℝ) ^ 2
        ≤ frobSq K' / (N : ℝ) ^ 2 :=
          div_le_div_of_nonneg_right (doubleCenter_frobSq_le K' (by omega)) (by positivity)
      _ ≤ (∑ i, ∑ j, (1 - exp (-ω)) ^ 2 * (X i ⬝ᵥ X j) ^ 2) / (N : ℝ) ^ 2 :=
          div_le_div_of_nonneg_right
            (sum_le_sum fun i _ => sum_le_sum fun j _ => hterm i j) (by positivity)
      _ = (1 - exp (-ω)) ^ 2 * m2V := by
          simp only [← mul_sum, mul_div_assoc, hsum_sq]
  unfold kernelScale
  calc
    Real.sqrt (frobSq (doubleCenter K) / (N : ℝ) ^ 2)
      ≤ Real.sqrt ((1 - exp (-ω)) ^ 2 * m2V) := Real.sqrt_le_sqrt hf
    _ = (1 - exp (-ω)) * Real.sqrt m2V := by
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq h1e]

/-- Jensen lower bound for positive-pair RBF similarity Â_X ≥ exp(ω (A_X - 1))
and direct Angular Log-MMD augmentation gap lower bound Δ_X ≥ exp(ω (A_X - 1)) - Ŝ_X. -/
theorem mmd_gap_lower_bound (X Xpos : Fin N → Fin D → ℝ) {ω : ℝ}
    (hN : 0 < N) :
    let A := (∑ i, X i ⬝ᵥ Xpos i) / N
    let Ahat := (∑ i, Angular.kernel ω (X i) (Xpos i)) / N
    let Shat := (∑ i, ∑ j, Angular.kernel ω (X i) (X j)) / (N : ℝ) ^ 2
    exp (ω * (A - 1)) ≤ Ahat ∧ exp (ω * (A - 1)) - Shat ≤ Ahat - Shat := by
  intro A Ahat Shat
  have hn : (0 : ℝ) < N := by positivity
  have hjensen : exp (ω * (A - 1)) ≤ Ahat := by
    have hstep (i : Fin N) :
        exp (ω * (A - 1)) * (1 + ω * (X i ⬝ᵥ Xpos i - A)) ≤
          Angular.kernel ω (X i) (Xpos i) := by
      have hexp := add_one_le_exp (ω * (X i ⬝ᵥ Xpos i - A))
      have hm := mul_le_mul_of_nonneg_left hexp (exp_pos (ω * (A - 1))).le
      have hsum : exp (ω * (A - 1)) * exp (ω * (X i ⬝ᵥ Xpos i - A)) =
          Angular.kernel ω (X i) (Xpos i) := by
        rw [← exp_add, Angular.kernel]
        congr 1
        ring
      linarith
    have havg := sum_le_sum fun i (_ : i ∈ univ) => hstep i
    have hlhs :
        (∑ i : Fin N, exp (ω * (A - 1)) * (1 + ω * (X i ⬝ᵥ Xpos i - A))) =
          (N : ℝ) * exp (ω * (A - 1)) := by
      rw [← mul_sum]
      have h0 : (∑ i : Fin N, (X i ⬝ᵥ Xpos i - A)) = 0 := by
        simp only [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, A]
        field_simp [hn.ne']
        ring
      simp only [sum_add_distrib, ← mul_sum, h0, mul_zero, add_zero, sum_const, card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_one]
      ring
    rw [hlhs] at havg
    exact (le_div_iff₀ hn).mpr (by linarith)
  exact ⟨hjensen, by linarith⟩

/-- Bhatia-Davis variance upper bound on σ_X² directly from Ŝ_X (Angular Log-MMD):
for K ∈ [lo, hi] with mean Ŝ = (∑ K) / N², σ_X² ≤ (hi - Ŝ)(Ŝ - lo). -/
theorem kernelScale_sq_bhatia_davis (K : Matrix (Fin N) (Fin N) ℝ) {lo hi : ℝ}
    (hN : 0 < N) (hbound : ∀ i j, lo ≤ K i j ∧ K i j ≤ hi) :
    let Shat := (∑ i, ∑ j, K i j) / (N : ℝ) ^ 2
    frobSq (doubleCenter K) / (N : ℝ) ^ 2 ≤ (hi - Shat) * (Shat - lo) := by
  intro Shat
  have hn : (0 : ℝ) < N := by positivity
  let K' : Matrix (Fin N) (Fin N) ℝ := Matrix.of fun i j => K i j - Shat
  have hmean : (∑ i, ∑ j, K i j) = (N : ℝ) ^ 2 * Shat := by
    simp only [Shat]; field_simp [hn.ne']
  have hvar : frobSq K' / (N : ℝ) ^ 2 ≤ (hi - Shat) * (Shat - lo) := by
    have hpt (i j : Fin N) :
        (K i j - Shat) ^ 2 ≤ (hi - Shat) * (Shat - lo) + (hi + lo - 2 * Shat) * (K i j - Shat) := by
      have ⟨hl, hh⟩ := hbound i j
      have hprod : 0 ≤ (hi - K i j) * (K i j - lo) := mul_nonneg (by linarith) (by linarith)
      nlinarith
    have hsum := sum_le_sum fun i (_ : i ∈ univ) => sum_le_sum fun j (_ : j ∈ univ) => hpt i j
    have hzero : (∑ i, ∑ j, (K i j - Shat)) = 0 := by
      simp only [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, hmean]
      ring
    have hrhs :
        (∑ i : Fin N, ∑ j : Fin N,
          ((hi - Shat) * (Shat - lo) + (hi + lo - 2 * Shat) * (K i j - Shat))) =
          (N : ℝ) ^ 2 * ((hi - Shat) * (Shat - lo)) := by
      simp only [sum_add_distrib, ← mul_sum, hzero, mul_zero, add_zero, sum_const, card_univ,
        Fintype.card_fin, nsmul_eq_mul]
      ring
    rw [hrhs] at hsum
    exact (div_le_iff₀ (by positivity)).mpr (by simpa [frobSq, K', mul_comm] using hsum)
  rw [← doubleCenter_sub_const K Shat hN]
  exact (div_le_div_of_nonneg_right (doubleCenter_frobSq_le K' hN) (by positivity)).trans hvar

/-! ### 3. Three-angle view-mismatch lower bound & infeasibility lower root -/

/-- Spherical triangle inequality for unit vectors in ℝ^M:
arccos(a · c) ≤ arccos(a · b) + arccos(b · c). -/
theorem arccos_triangle {M : ℕ} {a b c : Fin M → ℝ}
    (ha : a ⬝ᵥ a = 1) (hb : b ⬝ᵥ b = 1) (hc : c ⬝ᵥ c = 1) :
    arccos (a ⬝ᵥ c) ≤ arccos (a ⬝ᵥ b) + arccos (b ⬝ᵥ c) := by
  have hab : |a ⬝ᵥ b| ≤ 1 := abs_le.mpr (by have := dot_sq_le_one ha.le hb.le; constructor <;> nlinarith)
  have hbc : |b ⬝ᵥ c| ≤ 1 := abs_le.mpr (by have := dot_sq_le_one hb.le hc.le; constructor <;> nlinarith)
  have hac : |a ⬝ᵥ c| ≤ 1 := abs_le.mpr (by have := dot_sq_le_one ha.le hc.le; constructor <;> nlinarith)
  let α := arccos (a ⬝ᵥ b)
  let β := arccos (b ⬝ᵥ c)
  have hα0 : 0 ≤ α := arccos_nonneg _
  have hβ0 : 0 ≤ β := arccos_nonneg _
  by_cases hpi : α + β ≤ Real.pi
  · -- Reduce to cos(α + β) ≤ a · c via Cauchy-Schwarz on components orthogonal to b
    have hca : cos α = a ⬝ᵥ b := cos_arccos (abs_le.mp hab).1 (abs_le.mp hab).2
    have hcb : cos β = b ⬝ᵥ c := cos_arccos (abs_le.mp hbc).1 (abs_le.mp hbc).2
    have hsa : sin α = Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) := sin_arccos _
    have hsb : sin β = Real.sqrt (1 - (b ⬝ᵥ c) ^ 2) := sin_arccos _
    let u := a - (a ⬝ᵥ b) • b
    let v := c - (b ⬝ᵥ c) • b
    have hu : u ⬝ᵥ u = 1 - (a ⬝ᵥ b) ^ 2 := by
      simp only [u, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_eq_mul, ha, hb, dotProduct_comm b a]
      ring
    have hv : v ⬝ᵥ v = 1 - (b ⬝ᵥ c) ^ 2 := by
      simp only [v, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_eq_mul, hc, hb, dotProduct_comm c b]
      ring
    have huv : u ⬝ᵥ v = a ⬝ᵥ c - (a ⬝ᵥ b) * (b ⬝ᵥ c) := by
      simp only [u, v, sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul,
        smul_eq_mul, hb]
      ring
    have hcs : (u ⬝ᵥ v) ^ 2 ≤ (u ⬝ᵥ u) * (v ⬝ᵥ v) := by
      simpa only [dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ u v
    have hnn_u : 0 ≤ 1 - (a ⬝ᵥ b) ^ 2 := by nlinarith [abs_le.mp hab]
    have hnn_v : 0 ≤ 1 - (b ⬝ᵥ c) ^ 2 := by nlinarith [abs_le.mp hbc]
    have hroot : -(Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) * Real.sqrt (1 - (b ⬝ᵥ c) ^ 2)) ≤ u ⬝ᵥ v := by
      have hsq_le : (u ⬝ᵥ v) ^ 2 ≤
          (Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) * Real.sqrt (1 - (b ⬝ᵥ c) ^ 2)) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hnn_u, Real.sq_sqrt hnn_v, ← hu, ← hv]
        exact hcs
      have hp : 0 ≤ Real.sqrt (1 - (a ⬝ᵥ b) ^ 2) * Real.sqrt (1 - (b ⬝ᵥ c) ^ 2) := by positivity
      nlinarith
    have hcos : cos (α + β) ≤ a ⬝ᵥ c := by
      rw [Real.cos_add, hca, hcb, hsa, hsb]
      linarith [huv]
    have h2 : arccos (a ⬝ᵥ c) ≤ arccos (cos (α + β)) :=
      Real.arccos_le_arccos hcos
    rwa [Real.arccos_cos (by linarith) hpi] at h2
  · exact (arccos_le_pi _).trans (by linarith)

/-- Three-angle view-mismatch lower bound:
for unit centered kernels u, v and unit semantic-augmentation directions w_X, w_Y
(representing J_X - 1 and J_Y - 1),
  cos(min(π, θ_X + θ_view + θ_Y)) ≤ u · v.
Clamping at π prevents the spurious wrap-around when θ_X + θ_view + θ_Y > π. -/
theorem view_mismatch_triangle {M : ℕ} {u v wX wY : Fin M → ℝ}
    (hu : u ⬝ᵥ u = 1) (hv : v ⬝ᵥ v = 1) (hwX : wX ⬝ᵥ wX = 1) (hwY : wY ⬝ᵥ wY = 1) :
    let θX := arccos (u ⬝ᵥ wX)
    let θview := arccos (wX ⬝ᵥ wY)
    let θY := arccos (wY ⬝ᵥ v)
    cos (min Real.pi (θX + θview + θY)) ≤ u ⬝ᵥ v := by
  intro θX θview θY
  have h1 : arccos (u ⬝ᵥ wY) ≤ θX + θview := arccos_triangle hu hwX hwY
  have h2 : arccos (u ⬝ᵥ v) ≤ arccos (u ⬝ᵥ wY) + θY := arccos_triangle hu hwY hv
  have hsum : arccos (u ⬝ᵥ v) ≤ min Real.pi (θX + θview + θY) :=
    le_min (arccos_le_pi _) (by linarith)
  have hmin0 : 0 ≤ min Real.pi (θX + θview + θY) := by
    refine le_min Real.pi_pos.le ?_
    have hθX : 0 ≤ θX := arccos_nonneg _
    have hθv : 0 ≤ θview := arccos_nonneg _
    have hθY : 0 ≤ θY := arccos_nonneg _
    linarith
  have huv : |u ⬝ᵥ v| ≤ 1 :=
    abs_le.mpr (by have := dot_sq_le_one hu.le hv.le; constructor <;> nlinarith)
  have hcos := Real.strictAntiOn_cos.antitoneOn
    ⟨arccos_nonneg _, arccos_le_pi _⟩ ⟨hmin0, min_le_left _ _⟩ hsum
  rwa [cos_arccos (abs_le.mp huv).1 (abs_le.mp huv).2] at hcos

/-- Infeasibility lower root for Theorem 1 (unclamped chain):
any encoder satisfying a - b L ≤ χ √(D L) with a, b, D, χ > 0 and L ≥ 0 must satisfy
  L ≥ (2a / (√(χ² D + 4ab) + χ √D))².
Thus the region L < L₁ where the scalar ratio exceeds 1 is infeasible at finite χ. -/
theorem infeasibility_lower_root {a b D χ L : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hD : 0 < D) (hχ : 0 < χ) (hL : 0 ≤ L)
    (hchain : a - b * L ≤ χ * Real.sqrt (D * L)) :
    (2 * a / (Real.sqrt (χ ^ 2 * D + 4 * a * b) + χ * Real.sqrt D)) ^ 2 ≤ L := by
  let s := Real.sqrt L
  let r := 2 * a / (Real.sqrt (χ ^ 2 * D + 4 * a * b) + χ * Real.sqrt D)
  have hs0 : 0 ≤ s := Real.sqrt_nonneg L
  have hr0 : 0 < r := by unfold r; positivity
  have hsq_s : s ^ 2 = L := Real.sq_sqrt hL
  have hquad : 0 ≤ b * s ^ 2 + (χ * Real.sqrt D) * s - a := by
    have hmul : Real.sqrt (D * L) = Real.sqrt D * s := Real.sqrt_mul hD.le L
    rw [hmul, ← hsq_s] at hchain
    linarith
  have hdisc : 0 < χ ^ 2 * D + 4 * a * b := by positivity
  have hden : 0 < Real.sqrt (χ ^ 2 * D + 4 * a * b) + χ * Real.sqrt D := by positivity
  have hr_eq : b * r ^ 2 + (χ * Real.sqrt D) * r - a = 0 := by
    set Δ := Real.sqrt (χ ^ 2 * D + 4 * a * b)
    set q := χ * Real.sqrt D
    have hsq_disc : Δ ^ 2 = χ ^ 2 * D + 4 * a * b := Real.sq_sqrt hdisc.le
    have hsq_q : q ^ 2 = χ ^ 2 * D := by
      dsimp only [q]; rw [mul_pow, Real.sq_sqrt hD.le]
    have hrat : (Δ - q) * (Δ + q) = 4 * a * b := by nlinarith [hsq_disc, hsq_q]
    have hr_alt : r = (Δ - q) / (2 * b) := by
      unfold r
      rw [div_eq_div_iff hden.ne' (by positivity : (2 * b : ℝ) ≠ 0)]
      linarith
    rw [hr_alt]
    have h2b : (2 * b : ℝ) ≠ 0 := by positivity
    calc
      b * ((Δ - q) / (2 * b)) ^ 2 + q * ((Δ - q) / (2 * b)) - a
        = ((Δ - q) * (Δ + q) - 4 * a * b) / (4 * b) := by field_simp [h2b]; ring
      _ = 0 := by rw [hrat, sub_self, zero_div]
  have hfactor : (s - r) * (b * (s + r) + χ * Real.sqrt D) =
      (b * s ^ 2 + (χ * Real.sqrt D) * s - a) - (b * r ^ 2 + (χ * Real.sqrt D) * r - a) := by
    ring
  have hpos_f : 0 < b * (s + r) + χ * Real.sqrt D := by positivity
  have hs_ge_r : r ≤ s := by nlinarith [hfactor, hquad, hr_eq, hpos_f]
  calc
    r ^ 2 ≤ s ^ 2 := by nlinarith [hr0, hs0, hs_ge_r]
    _ = L := hsq_s

/-! ### 4. Concrete counterexamples: unshrunk MMSE vs. raw linear CKA, and mean-offset cosine -/

/-- For unshrunk zero-jitter MMSE, stretching coordinate 1 by s > 0 leaves the objective
identically equal to 1/2 (via `Covariance.congruence`), while driving the 2D unwhitened
centered linear CKA between X·diag(s, 1) and X·diag(1, s) to 2 s² / (s⁴ + 1) → 0.
(Note: finite-sample Ledoit-Wolf shrinkage breaks GL(D) invariance; see `RatioTrace.refit`.) -/
theorem unshrunk_mmse_gl_vs_linear_cka {s : ℝ} (hs : 0 < s) :
    let P : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![s, 1]
    let Q : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, s]
    Covariance.mmse (P * 1 * Pᵀ) (P * (1 + 1) * Pᵀ) = Covariance.mmse (1 : Matrix (Fin 2) (Fin 2) ℝ) (1 + 1) ∧
    (frobSq (Pᵀ * Q) / (Real.sqrt (frobSq (Pᵀ * P)) * Real.sqrt (frobSq (Qᵀ * Q)))) =
      (2 * s ^ 2) / (s ^ 4 + 1) := by
  intro P Q
  have hp : IsUnit P.det := by
    rw [Matrix.det_diagonal]
    simp [isUnit_iff_ne_zero, hs.ne']
  constructor
  · exact (Covariance.congruence (1 : Matrix (Fin 2) (Fin 2) ℝ) (1 + 1) P hp).1
  · have hPQ : frobSq (Pᵀ * Q) = 2 * s ^ 2 := by
      simp [frobSq, P, Q, Fin.sum_univ_two, Matrix.mul_apply, Matrix.diagonal]
      ring
    have hPP : frobSq (Pᵀ * P) = s ^ 4 + 1 := by
      simp [frobSq, P, Fin.sum_univ_two, Matrix.mul_apply, Matrix.diagonal]
      ring
    have hQQ : frobSq (Qᵀ * Q) = s ^ 4 + 1 := by
      simp [frobSq, Q, Fin.sum_univ_two, Matrix.mul_apply, Matrix.diagonal]
      ring
    rw [hPQ, hPP, hQQ, Real.mul_self_sqrt (by positivity)]

/-- Adding a constant mean offset c·(e₁ + e₂) to orthogonal unit vectors e₁, e₂ leaves
centered inner product 0 while inflating raw L2-normalized cosine to (2c² + 2c) / (2c² + 2c + 1) → 1.
(Linear CKA is translation-invariant; this distortion applies specifically to L2-normalized
cosine similarities used by raw InfoNCE and raw mkNN.) -/
theorem mean_offset_l2_cosine {c : ℝ} (hc : 0 ≤ c) :
    let u : Fin 2 → ℝ := ![1 + c, c]
    let v : Fin 2 → ℝ := ![c, 1 + c]
    (u ⬝ᵥ v) / (Real.sqrt (u ⬝ᵥ u) * Real.sqrt (v ⬝ᵥ v)) =
      (2 * c ^ 2 + 2 * c) / (2 * c ^ 2 + 2 * c + 1) := by
  intro u v
  have huv : u ⬝ᵥ v = 2 * c ^ 2 + 2 * c := by
    simp [u, v, dotProduct, Fin.sum_univ_two]; ring
  have huu : u ⬝ᵥ u = 2 * c ^ 2 + 2 * c + 1 := by
    simp [u, dotProduct, Fin.sum_univ_two]; ring
  have hvv : v ⬝ᵥ v = 2 * c ^ 2 + 2 * c + 1 := by
    simp [v, dotProduct, Fin.sum_univ_two]; ring
  rw [huv, huu, hvv, Real.mul_self_sqrt (by positivity)]

end StableSSL.Proxies
