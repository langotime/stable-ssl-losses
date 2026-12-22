module

public import StableSSL.LogCoupling
public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.Analysis.SpecialFunctions.Exponential
public import Mathlib.MeasureTheory.Constructions.HaarToSphere
public import Mathlib.MeasureTheory.Measure.Haar.InnerProductSpace
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Angular Log-MMD and spherical Gaussian kernels in losses/spherical.py. -/
open Finset Real MeasureTheory

@[expose] public noncomputable section

namespace StableSSL.Angular

variable {D B : ℕ} {κ : ℝ}

/-- The unclamped dot-product kernel used after normalization. -/
def kernel (κ : ℝ) (x y : Fin D → ℝ) : ℝ := exp (κ * (x ⬝ᵥ y - 1))

theorem chordal (t : ℝ) {x y : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (hy : y ⬝ᵥ y = 1) :
    kernel (2 * t) x y = exp (-t * ((x - y) ⬝ᵥ (x - y))) := by
  rw [kernel, sub_dotProduct, dotProduct_sub, dotProduct_sub, hx, hy, dotProduct_comm y x]
  congr 1
  ring

theorem kernel_bounds {x y : Fin D → ℝ} (hk : 0 ≤ κ)
    (hx : x ⬝ᵥ x ≤ 1) (hy : y ⬝ᵥ y ≤ 1) :
    exp (-2 * κ) ≤ kernel κ x y ∧ kernel κ x y ≤ 1 := by
  have h := dot_sq_le_one hx hy
  rw [kernel, exp_le_exp, exp_le_one_iff]
  constructor
  · nlinarith [mul_nonneg hk (show 0 ≤ x ⬝ᵥ y + 1 by nlinarith)]
  · exact mul_nonpos_of_nonneg_of_nonpos hk (by nlinarith)

/-- All degree-r coordinate products, including the empty product at degree zero. -/
def features (r : ℕ) (x : Fin D → ℝ) (s : Fin r → Fin D) : ℝ := ∏ k, x (s k)

theorem feature_dot (r : ℕ) (x y : Fin D → ℝ) :
    features r x ⬝ᵥ features r y = (x ⬝ᵥ y) ^ r := by
  simpa [features, dotProduct, prod_mul_distrib] using
    (Fintype.prod_sum (fun (_ : Fin r) (i : Fin D) => x i * y i)).symm

private def coeff (κ : ℝ) (r : ℕ) := exp (-κ) * (κ ^ r / r.factorial)

private theorem kernel_series (κ : ℝ) (x y : Fin D → ℝ) :
    HasSum (fun r => coeff κ r * (x ⬝ᵥ y) ^ r) (kernel κ x y) := by
  have h := (NormedSpace.expSeries_div_hasSum_exp (κ * (x ⬝ᵥ y))).mul_left (exp (-κ))
  rw [← Real.exp_eq_exp_ℝ, ← exp_add, show -κ + κ * (x ⬝ᵥ y) = κ * (x ⬝ᵥ y - 1) by ring] at h
  exact h.congr_fun fun r => by simp only [coeff, mul_pow]; ring

private theorem self_nonneg {ι : Type} [Fintype ι] (x : ι → ℝ) : 0 ≤ x ⬝ᵥ x :=
  sum_nonneg fun i _ => mul_self_nonneg (x i)

/-- Positive semidefiniteness holds even off the unit sphere. -/
theorem kernel_psd (hk : 0 ≤ κ) (X : Fin B → Fin D → ℝ) (w : Fin B → ℝ) :
    0 ≤ ∑ i, ∑ j, w i * w j * kernel κ (X i) (X j) := by
  have hs := hasSum_sum (s := univ) fun i _ => hasSum_sum (s := univ) fun j _ =>
    (kernel_series κ (X i) (X j)).mul_left (w i * w j)
  refine hasSum_le (fun r => ?_) hasSum_zero hs
  have h := mul_nonneg (show 0 ≤ coeff κ r by unfold coeff; positivity)
    (self_nonneg (∑ i, w i • features r (X i)))
  rw [sum_dotProduct] at h
  simpa only [dotProduct_sum, smul_dotProduct, dotProduct_smul, smul_eq_mul,
    feature_dot, mul_sum, mul_assoc, mul_left_comm, mul_comm] using h

/-! ### V-statistic and finite-batch bias -/

def raw (κ c : ℝ) (X : Fin B → Fin D → ℝ) : ℝ :=
  (∑ i, ∑ j, kernel κ (X i) (X j)) / (B : ℝ) ^ 2 - c

/-- The expected V-statistic uses only the diagonal and the off-diagonal pair mean. -/
private theorem diagonal_bias (c : ℝ) (K : Fin B → Fin B → ℝ) (hb : 0 < B)
    (diag : ∀ i, K i i = 1) (off : ∀ i j, i ≠ j → K i j = c) :
    (∑ i, ∑ j, K i j) / (B : ℝ) ^ 2 - c = (1 - c) / B := by
  have row (i : Fin B) : (∑ j, K i j) = 1 + (B - 1 : ℝ) * c := by
    rw [← add_sum_erase _ _ (mem_univ i), diag]
    have h : (∑ j ∈ univ.erase i, K i j) = ∑ _j ∈ univ.erase i, c :=
      sum_congr rfl fun j hj => off i j (mem_erase.mp hj).1.symm
    rw [h]
    simp [card_erase_of_mem, Nat.cast_sub hb]
  simp only [row, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- Pairwise independence of uniform rows suffices. Only the off-diagonal
kernel expectations enter the proof, so no independence of all B rows is needed. -/
theorem expected_raw {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → Fin B → Fin D → ℝ) (hb : 0 < B) (hx : ∀ ω i, X ω i ⬝ᵥ X ω i = 1)
    (c : ℝ) (hi : ∀ i j, Integrable (fun ω => kernel κ (X ω i) (X ω j)) μ)
    (off : ∀ i j, i ≠ j → (∫ ω, kernel κ (X ω i) (X ω j) ∂μ) = c) :
    (∫ ω, raw κ c (X ω) ∂μ) = (1 - c) / B := by
  have row (i : Fin B) := integrable_finsetSum univ (fun j _ => hi i j)
  unfold raw
  rw [integral_sub ((integrable_finsetSum univ (fun i _ => row i)).div_const _) (integrable_const c),
    integral_div, integral_finsetSum univ (fun i _ => row i)]
  simp only [integral_finsetSum univ (fun j _ => hi _ j), integral_const,
    probReal_univ, one_smul]
  exact diagonal_bias c _ hb (fun i => by simp [kernel, hx]) off

/-! ### Reference moments and kernel mean on the sphere -/

section Sphere

variable {Ω : Type} [MeasurableSpace Ω] [TopologicalSpace Ω] [CompactSpace Ω]
  [BorelSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {Y : Ω → Fin D → ℝ}

/-- For any reference law with direction-independent projection moments, each
power of the dot product contributes a squared feature-mean discrepancy. -/
theorem moment_gap (X : Fin B → Fin D → ℝ) (hb : 0 < B)
    (hx : ∀ i, X i ⬝ᵥ X i = 1) (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) (hc : Continuous Y)
    (r : ℕ) (c : ℝ) (hm : ∀ x, x ⬝ᵥ x = 1 → (∫ ω, (x ⬝ᵥ Y ω) ^ r ∂μ) = c) :
    c ≤ (∑ i, ∑ j, (X i ⬝ᵥ X j) ^ r) / (B : ℝ) ^ 2 := by
  let m := fun s => ∫ ω, features r (Y ω) s ∂μ
  have avg (z : (Fin r → Fin D) → ℝ) :
      (∫ ω, z ⬝ᵥ features r (Y ω) ∂μ) = z ⬝ᵥ m := by
    unfold dotProduct
    rw [integral_finsetSum]
    · simp only [integral_const_mul, m]
    · intro s _
      apply Continuous.integrable_of_hasCompactSupport _ (HasCompactSupport.of_compactSpace _)
      unfold features
      fun_prop
  have cross (x) (h : x ⬝ᵥ x = 1) : features r x ⬝ᵥ m = c := by
    rw [← avg]
    simp_rw [feature_dot, hm x h]
  have mm : m ⬝ᵥ m = c := by
    rw [← avg]
    simp_rw [dotProduct_comm m, fun ω => cross _ (hy ω)]
    simp
  let S := ∑ i, features r (X i)
  have sm : S ⬝ᵥ m = B * c := by
    simp [S, sum_dotProduct, fun i => cross _ (hx i)]
  have ss : S ⬝ᵥ S = ∑ i, ∑ j, (X i ⬝ᵥ X j) ^ r := by
    unfold S
    rw [sum_dotProduct]
    simp only [dotProduct_sum, feature_dot]
  have h := self_nonneg (S - (B : ℝ) • m)
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, dotProduct_smul,
    dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul, smul_eq_mul,
    dotProduct_comm m S, sm, mm, ss] at h
  exact (le_div_iff₀ (by positivity)).mpr (by linarith)

omit [CompactSpace Ω] in
private theorem weighted_series (hk : 0 ≤ κ) (hc : Continuous Y)
    (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1)
    (w : Ω → ℝ) (hw : Continuous w) (hb : ∀ ω, |w ω| ≤ 1) :
    HasSum (fun r => coeff κ r * ∫ ω, w ω * (x ⬝ᵥ Y ω) ^ r ∂μ)
      (∫ ω, w ω * kernel κ x (Y ω) ∂μ) := by
  simp_rw [← integral_const_mul]
  apply hasSum_integral_of_dominated_convergence (fun r _ => coeff κ r)
  · intro r
    apply Continuous.aestronglyMeasurable
    unfold dotProduct
    fun_prop
  · intro r
    refine Filter.Eventually.of_forall fun ω => ?_
    have hab : |x ⬝ᵥ Y ω| ≤ 1 := abs_le.mpr (by
      have h := dot_sq_le_one hx.le (hy ω).le
      constructor <;> nlinarith)
    rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_pow, abs_of_nonneg (show 0 ≤ coeff κ r by
      unfold coeff; positivity)]
    exact mul_le_of_le_one_right (by unfold coeff; positivity)
      ((mul_le_of_le_one_right (abs_nonneg _) (pow_le_one₀ (abs_nonneg _) hab)).trans (hb ω))
  · exact Filter.Eventually.of_forall fun _ => by
      simpa only [hx, one_pow, mul_one] using (kernel_series κ x x).summable
  · exact integrable_const _
  · exact Filter.Eventually.of_forall fun ω => by
      simpa only [mul_left_comm (w ω)] using (kernel_series κ x (Y ω)).mul_left (w ω)

omit [CompactSpace Ω] in
private theorem integrated_series (hk : 0 ≤ κ) (hc : Continuous Y)
    (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) :
    HasSum (fun r => coeff κ r * ∫ ω, (x ⬝ᵥ Y ω) ^ r ∂μ)
      (∫ ω, kernel κ x (Y ω) ∂μ) := by
  simpa using weighted_series (μ := μ) hk hc hy hx (fun _ => 1) continuous_const (by simp)

/-- Equal-length projections have equal moments, as for the uniform sphere. -/
def IsSpherical (μ : Measure Ω) (Y : Ω → Fin D → ℝ) : Prop :=
  ∀ (r : ℕ) (x y : Fin D → ℝ), x ⬝ᵥ x = y ⬝ᵥ y →
    (∫ ω, (x ⬝ᵥ Y ω) ^ r ∂μ) = ∫ ω, (y ⬝ᵥ Y ω) ^ r ∂μ

open Polynomial in
/-- Compare the quadratic coefficient of a tilted projection in a coordinate plane. -/
private theorem mixed {f g : Ω → ℝ} (hf : Continuous f) (hg : Continuous g)
    (m : ℕ) (c : ℝ) (h : ∀ t : ℝ, (∫ ω, (t * f ω + g ω) ^ (2 * m + 2) ∂μ) =
      (t ^ 2 + 1) ^ (m + 1) * c) :
    (2 * (m : ℝ) + 1) * (∫ ω, f ω ^ 2 * g ω ^ (2 * m) ∂μ) = c := by
  let n := 2 * m + 2
  let a (i : ℕ) := (∫ ω, f ω ^ i * g ω ^ (n - i) ∂μ) * (n.choose i : ℝ)
  have eq : (∑ i ∈ range (n + 1), C (a i) * X ^ i) =
      ∑ i ∈ range (m + 2), C (((m + 1).choose i : ℝ) * c) * X ^ (2 * i) := by
    apply Polynomial.funext
    intro t
    simp only [eval_finsetSum, eval_mul, eval_pow, eval_C, eval_X]
    trans (∫ ω, (t * f ω + g ω) ^ n ∂μ)
    · simp_rw [add_pow]
      rw [integral_finsetSum]
      · refine sum_congr rfl fun i _ => ?_
        rw [integral_mul_const]
        simp only [a, mul_pow, mul_assoc, integral_const_mul]
        ring
      · intro i _
        apply Continuous.integrable_of_hasCompactSupport _ (HasCompactSupport.of_compactSpace _)
        fun_prop
    · rw [h, add_pow, sum_mul]
      exact sum_congr rfl fun i _ => by rw [pow_mul, one_pow]; ring
  have e := congrArg (fun p : ℝ[X] => p.coeff 2) eq
  have hc : n.choose 2 = (m + 1) * (2 * m + 1) := by
    rw [Nat.choose_two_right, show n - 1 = 2 * m + 1 by omega,
      show n = 2 * (m + 1) by omega, mul_assoc, Nat.mul_div_cancel_left _ (by decide)]
  have iffTwo (i : ℕ) : 2 = 2 * i ↔ 1 = i := by omega
  simp only [finsetSum_coeff, coeff_C_mul_X_pow, iffTwo, sum_ite_eq] at e
  simp [a, hc, show n - 2 = 2 * m by omega, show 2 < n + 1 by omega] at e
  apply mul_left_cancel₀ (by positivity : (m : ℝ) + 1 ≠ 0)
  linarith

/-- The uniform even-moment recursion obtained by summing over the coordinates. -/
theorem moment_step (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) (hc : Continuous Y)
    (hs : IsSpherical μ Y) (i : Fin D) (m : ℕ) :
    ((D : ℝ) + 2 * m) * (∫ ω, Y ω i ^ (2 * m + 2) ∂μ) =
    (2 * (m : ℝ) + 1) * (∫ ω, Y ω i ^ (2 * m) ∂μ) := by
  let c := ∫ ω, Y ω i ^ (2 * m + 2) ∂μ
  let f (j : Fin D) := ∫ ω, Y ω j ^ 2 * Y ω i ^ (2 * m) ∂μ
  have off (j : Fin D) (hj : j ≠ i) : (2 * (m : ℝ) + 1) * f j = c := by
    apply mixed (continuous_apply j |>.comp hc) (continuous_apply i |>.comp hc)
    intro t
    let r := √(t ^ 2 + 1)
    have hr : r ^ 2 = t ^ 2 + 1 := Real.sq_sqrt (by positivity)
    have eq := hs (2 * m + 2) (t • Pi.single j 1 + Pi.single i 1) (r • Pi.single i 1)
      (by simp [dotProduct_add, dotProduct_smul, hj, Ne.symm hj]; nlinarith)
    have hpow : r ^ (2 * m + 2) = (t ^ 2 + 1) ^ (m + 1) := by rw [← hr, ← pow_mul]; ring_nf
    simpa only [add_dotProduct, smul_dotProduct, single_dotProduct, smul_eq_mul, one_mul,
      mul_pow, hpow, integral_const_mul, c, Function.comp_apply] using eq
  have diag : f i = c := by simp only [f, c, ← pow_add, add_comm 2]
  have total : (∑ j, f j) = ∫ ω, Y ω i ^ (2 * m) ∂μ := by
    unfold f
    rw [← integral_finsetSum]
    · have unit (ω) : (∑ j, Y ω j ^ 2) = 1 := by simpa only [sq, dotProduct] using hy ω
      simp_rw [← sum_mul, unit, one_mul]
    · intro j _
      apply Continuous.integrable_of_hasCompactSupport _ (HasCompactSupport.of_compactSpace _)
      fun_prop
  rw [← total, ← add_sum_erase _ _ (mem_univ i), diag, mul_add, mul_sum]
  have e : (∑ j ∈ univ.erase i, (2 * (m : ℝ) + 1) * f j) = ((D : ℝ) - 1) * c := by
    rw [sum_congr rfl (fun j hj => off j (mem_erase.mp hj).1)]
    simp [card_erase_of_mem, Nat.cast_sub (show 1 ≤ D from Nat.zero_lt_of_lt i.isLt)]
  rw [e]
  unfold c
  ring

/-- Second moment averaged over a spherical direction. -/
theorem scaled_projection
    (hd : 0 < D) (W : Ω → Fin D → ℝ) (hw : ∀ ω, W ω ⬝ᵥ W ω = 1) (hc : Continuous W)
    (hs : IsSpherical μ W) (x : Fin D → ℝ) :
    (∫ ω, ((√(D : ℝ) • x) ⬝ᵥ W ω) ^ 2 ∂μ) = x ⬝ᵥ x := by
  let i : Fin D := ⟨0, hd⟩
  have h := moment_step hw hc hs i 0
  norm_num at h
  have hn : 0 ≤ x ⬝ᵥ x := sum_nonneg fun _ _ => mul_self_nonneg _
  have e := hs 2 x (√(x ⬝ᵥ x) • Pi.single i 1) (by
    simp [dotProduct_smul, Real.mul_self_sqrt hn])
  simp only [smul_dotProduct, single_dotProduct, one_mul, smul_eq_mul, mul_pow,
    integral_const_mul, sq_sqrt hn, sq_sqrt (Nat.cast_nonneg D)] at e ⊢
  rw [e, mul_left_comm, h, mul_one]

/-- The m-th term of ₀F₁(D/2; κ²/4) before multiplication by exp(-κ). -/
def term (D : ℕ) (κ : ℝ) (m : ℕ) : ℝ :=
  (κ ^ 2 / 4) ^ m / (m.factorial * ∏ j ∈ range m, ((D : ℝ) / 2 + j))

theorem term_step (D : ℕ) (κ : ℝ) (m : ℕ) :
    term D κ (m + 1) = term D κ m * ((κ ^ 2 / 4) / ((m + 1 : ℝ) * (D / 2 + m : ℝ))) := by
  rw [term, term, pow_succ, Nat.factorial_succ, prod_range_succ]
  push_cast
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

def baseline (D : ℕ) (κ : ℝ) := exp (-κ) * ∑' m, term D κ m

private theorem term_summable (κ : ℝ) (hd : 0 < D) : Summable (term D κ) := by
  refine Summable.of_nonneg_of_le (fun m => by unfold term; positivity) ?_
    (NormedSpace.expSeries_div_hasSum_exp (κ ^ 2 / 2)).summable
  intro m
  have h : (1 / 2 : ℝ) ^ m ≤ ∏ j ∈ range m, ((D : ℝ) / 2 + j) := by
    have hd1 : (1 : ℝ) ≤ D := by exact_mod_cast hd
    simpa using prod_le_prod₀ (s := range m) (f := fun _ => (1 / 2 : ℝ))
      (g := fun j : ℕ => (D : ℝ) / 2 + j) (fun _ _ => by norm_num)
      (fun j _ => by linarith [Nat.cast_nonneg (α := ℝ) j])
  calc
    term D κ m ≤ (κ ^ 2 / 4) ^ m / (m.factorial * (1 / 2 : ℝ) ^ m) :=
      div_le_div_of_nonneg_left (by positivity) (by positivity)
        (mul_le_mul_of_nonneg_left h (by positivity))
    _ = _ := by rw [mul_comm (m.factorial : ℝ), ← div_div, ← div_pow]; ring_nf

private theorem sum_moments (hd : 0 < D) (M : ℕ → ℝ) {L : ℝ}
    (series : HasSum (fun r => coeff κ r * M r) L)
    (odd : ∀ m, M (2 * m + 1) = 0)
    (rec : ∀ m : ℕ, ((D : ℝ) + 2 * m) * M (2 * m + 2) =
      (2 * (m : ℝ) + 1) * M (2 * m)) :
    L = M 0 * baseline D κ := by
  let a (r : ℕ) := κ ^ r / r.factorial * M r
  have even (m : ℕ) : a (2 * m) = M 0 * term D κ m := by
    induction m with
    | zero => simp [term, a]
    | succ m ih =>
      rw [term_step, ← mul_assoc, ← ih, Nat.mul_succ]
      have step := rec m
      unfold a
      rw [Nat.factorial_succ, Nat.factorial_succ, pow_add]
      push_cast
      rw [show (D / 2 + m : ℝ) = (D + 2 * m) / 2 by ring]
      rw [mul_comm, ← eq_div_iff (by positivity : (D : ℝ) + 2 * m ≠ 0)] at step
      rw [step]
      field_simp
      ring
  have he : HasSum (fun m => a (2 * m)) (M 0 * ∑' m, term D κ m) := by
    simp_rw [even]
    exact (term_summable κ hd).hasSum.mul_left _
  have ho : HasSum (fun m => a (2 * m + 1)) 0 := by
    simp [a, odd]
  have h := (HasSum.even_add_odd he ho).mul_left (exp (-κ))
  rw [add_zero, mul_left_comm] at h
  exact series.unique (by simpa only [a, coeff, baseline, mul_assoc] using h)

omit [CompactSpace Ω] [BorelSpace Ω] [TopologicalSpace Ω] [IsProbabilityMeasure μ] in
private theorem odd_moment (hs : IsSpherical μ Y) (i : Fin D) (m : ℕ) :
    (∫ ω, Y ω i ^ (2 * m + 1) ∂μ) = 0 := by
  have neg := hs (2 * m + 1) (Pi.single i 1) (-Pi.single i 1) (by simp)
  simp only [neg_dotProduct, single_dotProduct, one_mul, Odd.neg_pow (show Odd (2 * m + 1)
    from ⟨m, rfl⟩), integral_neg] at neg
  linarith

/-- Integrate the kernel series using the even-moment recursion and odd symmetry. -/
theorem uniform_expectation (hk : 0 ≤ κ) (hd : 0 < D) (hc : Continuous Y)
    (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) (hs : IsSpherical μ Y)
    {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) :
    (∫ ω, kernel κ x (Y ω) ∂μ) = baseline D κ := by
  let i : Fin D := ⟨0, hd⟩
  have h := sum_moments (κ := κ) hd (fun r => ∫ ω, Y ω i ^ r ∂μ)
    ((integrated_series hk hc hy hx).congr_fun fun r => by
      rw [hs r x (Pi.single i 1) (by simp [hx])]
      simp) (odd_moment hs i) (moment_step hy hc hs i)
  simpa using h

/-- Weighting by the squared tangent length shifts the projection law by two dimensions. -/
theorem tangent_expectation (hk : 0 ≤ κ) (hd : 0 < D) (hc : Continuous Y)
    (hy : ∀ ω, Y ω ⬝ᵥ Y ω = 1) (hs : IsSpherical μ Y)
    {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) :
    (∫ ω, (1 - (x ⬝ᵥ Y ω) ^ 2) * kernel κ x (Y ω) ∂μ) =
      ((D : ℝ) - 1) / D * baseline (D + 2) κ := by
  let i : Fin D := ⟨0, hd⟩
  let M (r : ℕ) := ∫ ω, Y ω i ^ r ∂μ
  have series := weighted_series (μ := μ) hk hc hy hx (fun ω => 1 - (x ⬝ᵥ Y ω) ^ 2)
    (by unfold dotProduct; fun_prop) (fun ω => abs_le.mpr (by
      have h := dot_sq_le_one hx.le (hy ω).le
      constructor <;> nlinarith))
  have h := sum_moments (κ := κ) (D := D + 2) (by omega) (fun r => M r - M (r+2))
    (series.congr_fun fun r => by
      have hi (n : ℕ) : Integrable (fun ω => (x ⬝ᵥ Y ω) ^ n) μ :=
        Continuous.integrable_of_hasCompactSupport (by unfold dotProduct; fun_prop)
          (HasCompactSupport.of_compactSpace _)
      have he (n : ℕ) : (∫ ω, (x ⬝ᵥ Y ω) ^ n ∂μ) = M n := by
        rw [hs n x (Pi.single i 1) (by simp [hx])]
        simp [M]
      simp_rw [sub_mul, one_mul, ← pow_add, Nat.add_comm 2 r, integral_sub (hi r) (hi (r+2)), he])
    (fun m => by rw [show 2*m+1+2 = 2*(m+1)+1 by omega]; simp [M, odd_moment hs i])
    (fun m => by
      have e := moment_step hy hc hs i (m+1)
      rw [Nat.mul_succ] at e
      push_cast at e ⊢
      unfold M
      linarith [moment_step hy hc hs i m])
  have e := moment_step hy hc hs i 0
  norm_num at e
  rw [h]
  congr 1
  simp [M]
  field_simp
  linarith

end Sphere

section Surface

open scoped InnerProductSpace Pointwise
open Metric MeasureTheory.Measure

local notation "E" => EuclideanSpace ℝ (Fin D)
local notation "S" => sphere (0 : E) 1

/-- Surface area is invariant because the cones over rotated patches have equal volume. -/
theorem sphere_map (f : E ≃ₗᵢ[ℝ] E) :
    let g : S → S := fun z => ⟨f z, by simp⟩
    Measure.map g (volume : Measure E).toSphere = (volume : Measure E).toSphere := by
  intro g
  have hg : Measurable g := by unfold g; fun_prop
  ext s hs
  rw [Measure.map_apply hg hs, Measure.toSphere_apply' _ (hg hs), Measure.toSphere_apply' _ hs]
  congr 1
  conv_rhs => rw [← f.measurePreserving.measure_preimage_emb f.toHomeomorph.measurableEmbedding]
  congr 1
  ext z
  simp only [Set.mem_preimage, Set.mem_smul, Set.mem_image]
  constructor
  · rintro ⟨r, hr, _, ⟨v, hv, rfl⟩, rfl⟩
    exact ⟨r, hr, f v, ⟨g v, hv, rfl⟩, (map_smul f r v.val).symm⟩
  · rintro ⟨r, hr, _, ⟨v, hv, rfl⟩, he⟩
    let u : S := ⟨f.symm v, by simp⟩
    have e : g u = v := Subtype.ext (f.apply_symm_apply _)
    refine ⟨r, hr, u.val, ⟨u, e.symm ▸ hv, rfl⟩, f.injective ?_⟩
    rw [map_smul, show f u = v from congrArg Subtype.val e, he]

/-- Reflection exchanges any two projections of equal length. -/
theorem surface_spherical (hd : 0 < D) :
    let σ := (volume : Measure E).toSphere
    let μ := (σ Set.univ)⁻¹ • σ
    IsProbabilityMeasure μ ∧ IsSpherical μ (fun z : S => z.val.ofLp) := by
  intro σ μ
  have : NeZero D := ⟨hd.ne'⟩
  constructor
  · exact ⟨by unfold μ; rw [smul_apply, smul_eq_mul,
      ENNReal.inv_mul_cancel (measure_univ_ne_zero.mpr (Measure.toSphere_ne_zero _))
        (measure_ne_top _ _)]⟩
  intro r x y h
  let a : E := WithLp.toLp 2 x
  let b : E := WithLp.toLp 2 y
  have hn : ‖a‖ = ‖b‖ := by
    have he : ‖a‖ ^ 2 = ‖b‖ ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
      rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
      simpa [a, b] using h
    nlinarith [norm_nonneg a, norm_nonneg b]
  let f := (ℝ ∙ (a - b))ᗮ.reflection
  have hf : f a = b := Submodule.reflection_sub hn
  let g : S → S := fun z => ⟨f z, by simp⟩
  have hg : Measurable g := by unfold g; fun_prop
  have hm : Measure.map g μ = μ := by unfold μ; rw [Measure.map_smul _ hg.aemeasurable, sphere_map]
  conv_rhs => rw [← hm, integral_map hg.aemeasurable (by unfold dotProduct; fun_prop)]
  congr 1
  funext z
  have e := f.inner_map_map z.val a
  rw [hf] at e
  simpa [EuclideanSpace.inner_eq_star_dotProduct, a, b, g] using congrArg (· ^ r) e.symm

/-- For unit rows, subtracting the exact surface mean needs no clamp. -/
theorem raw_nonneg (X : Fin B → Fin D → ℝ) (hb : 0 < B) (hk : 0 ≤ κ)
    (hx : ∀ i, X i ⬝ᵥ X i = 1) (hd : 0 < D) :
    0 ≤ raw κ (baseline D κ) X := by
  obtain ⟨hp, hsph⟩ := surface_spherical hd
  let Y : S → Fin D → ℝ := fun z => z.val.ofLp
  have hc : Continuous Y := by unfold Y; fun_prop
  have hy (z : S) : Y z ⬝ᵥ Y z = 1 := by
    have h := real_inner_self_eq_norm_sq z.val
    rw [EuclideanSpace.inner_eq_star_dotProduct] at h
    simpa [Y] using h
  let u := X ⟨0, hb⟩
  have hu : u ⬝ᵥ u = 1 := hx _
  rw [← uniform_expectation hk hd hc hy hsph hu]
  have hs := hasSum_sum (s := univ) fun i _ => hasSum_sum (s := univ) fun j _ =>
    kernel_series κ (X i) (X j)
  refine sub_nonneg.mpr (hasSum_le (fun r => ?_) (integrated_series hk hc hy hu)
    (hs.div_const ((B : ℝ) ^ 2)))
  simp only [← mul_sum, mul_div_assoc]
  exact mul_le_mul_of_nonneg_left (moment_gap X hb hx hy hc r _
    (fun x h => hsph r x u (h.trans hu.symm)))
    (by unfold coeff; positivity)

end Surface

/-! ### Normalization floor, CC-PR comparison and log coupling -/

/-- Zero rows have diagonal exp(-κ) and the raw subtraction is strictly negative. -/
theorem zero_rows (hd : 0 < D) (hb : 0 < B) (hk : 0 < κ) :
    raw κ (baseline D κ) (fun _ : Fin B => (0 : Fin D → ℝ)) < 0 := by
  have pos : 0 < term D κ 1 := by simp [term]; positivity
  have h := (term_summable κ hd).sum_le_tsum (range 2)
    (fun _ _ => by unfold term; positivity)
  rw [sum_range_succ, sum_range_one, show term D κ 0 = 1 by simp [term]] at h
  have lt := mul_lt_mul_of_pos_left (lt_of_lt_of_le (lt_add_of_pos_right _ pos) h) (exp_pos (-κ))
  simp only [raw, baseline, kernel, zero_dotProduct, zero_sub, mul_neg, mul_one,
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [← mul_assoc, ← sq, mul_div_cancel_left₀ _ (by positivity), sub_neg]
  simpa using lt

/-- Through degree two in the exponential series, restore the diagonal of
CC-PR's off-diagonal M₂ and subtract the uniform second moment 1/D. -/
theorem quadratic (X : Matrix (Fin B) (Fin D) ℝ) (hb : 2 ≤ B)
    (hx : ∀ i, X i ⬝ᵥ X i = 1) (κ : ℝ) :
    let s := ∑ i, X i
    (∑ i, ∑ j, (1 + κ * (X i ⬝ᵥ X j) + κ ^ 2 / 2 * (X i ⬝ᵥ X j) ^ 2)) / (B : ℝ) ^ 2 -
      (1 + κ ^ 2 / 2 * (1 / D)) =
    κ * (s ⬝ᵥ s / (B : ℝ) ^ 2) + κ ^ 2 / 2 *
      (1 / B + (B - 1 : ℝ) / B * CCPR.m2 X - 1 / D) := by
  have h : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  have q := sum_excluding_self univ (fun i j => (X i ⬝ᵥ X j) ^ 2)
  simp only [hx, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at q
  intro s
  have l : s ⬝ᵥ s = ∑ i, ∑ j, X i ⬝ᵥ X j := by
    exact (sum_dotProduct univ (fun i => X i) s).trans
      (sum_congr rfl fun i _ => dotProduct_sum (X i) univ (fun j => X j))
  rw [l, CCPR.m2, q]
  simp only [sum_add_distrib, ← mul_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- The actual log coupling, including both clamps and the per-view reduction. -/
def loss {V : ℕ} (G : Finset (Fin V)) (Z : Fin B → Fin V → Fin D → ℝ)
    (κ p ε : ℝ) : ℝ :=
  LogCoupling.loss (max (coherence G Z) 1e-6) p ε
    (fun v => max (raw κ (baseline D κ) (fun i => Z i v)) 0)

theorem loss_floor {V : ℕ} (G : Finset (Fin V)) (Z : Fin B → Fin V → Fin D → ℝ)
    (hb : 0 < B) (hv : 2 ≤ V) (hg : G.Nonempty) (hz : ∀ i v, Z i v ⬝ᵥ Z i v ≤ 1)
    {p ε : ℝ} (hp : 0 ≤ p) (he : 0 < ε) :
    p * log ε ≤ loss G Z κ p ε :=
  LogCoupling.lower_bound (by omega) (coherence_bounds G Z hb hv hg hz).2
    (by norm_num) (by norm_num) hp he fun _ => le_max_right _ _

end StableSSL.Angular
