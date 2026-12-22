module

public import StableSSL.Helmert
public import StableSSL.SWD
public import StableSSL.Gradients
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open Finset Real Matrix StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.VISReg

variable {B D M V : ℕ} (X : Matrix (Fin B) (Fin D) ℝ) (j : Fin D) {δ : ℝ}

def variance := (∑ i, center X i j ^ 2) / B

def std (δ : ℝ) := max (√(variance X j)) δ

def standardize (δ : ℝ) : Matrix (Fin B) (Fin D) ℝ :=
  of fun i k => center X i k / std X k δ

theorem centered (hb : 0 < B) : ∑ i, center X i j = 0 := by
  simp [center, meanRow, sum_sub_distrib]
  field_simp
  simp

theorem energy (hb : 0 < B) :
    (∑ i, X i j ^ 2) / B = variance X j + meanRow X j ^ 2 := by
  simpa [variance, center, meanRow] using mse_anchor (fun i => X i j) 0 hb

theorem covariance : variance X j = scatter (center X) B j j := by
  simp [variance, scatter, Matrix.mul_apply, sq, div_eq_inv_mul]

theorem standardized (hb : 0 < B) :
    meanRow (standardize X δ) j = 0 ∧
    variance (standardize X δ) j = variance X j / std X j δ ^ 2 := by
  have h : meanRow (standardize X δ) j = 0 := by
    simp only [meanRow, standardize, of_apply, ← sum_div, centered X j hb, zero_div]
  refine ⟨h, ?_⟩
  unfold variance
  simp only [center, of_apply, h, sub_zero]
  simp only [standardize, center, of_apply, div_pow, ← sum_div]
  ring

theorem unit_variance (hb : 0 < B) (hd : 0 < δ) :
    variance (standardize X δ) j = 1 ↔ δ ≤ √(variance X j) := by
  constructor
  · intro hv
    by_contra! h
    rw [(standardized X j hb).2, std, max_eq_right h.le] at hv
    exact (ne_of_lt ((div_lt_one (by positivity)).mpr ((sqrt_lt' hd).mp h))) hv
  intro h
  have hv : 0 < variance X j := sqrt_pos.mp (hd.trans_le h)
  rw [(standardized X j hb).2, std, max_eq_left h, sq_sqrt hv.le, div_self hv.ne']

theorem rescale {a : ℝ} (ha : 0 < a) (h : δ ≤ √(variance X j))
    (haδ : δ ≤ a * √(variance X j)) (i : Fin B) :
    standardize (a • X) δ i j = standardize X δ i j := by
  have hc (k : Fin B) : center (a • X) k j = a * center X k j := by
    simp [center, meanRow, ← mul_sum, mul_sub, mul_div_assoc]
  have hv : variance (a • X) j = a ^ 2 * variance X j := by
    simp only [variance, hc, mul_pow, ← mul_sum, mul_div_assoc]
  simp only [standardize, of_apply, std, hc, hv, sqrt_mul (sq_nonneg a), sqrt_sq ha.le,
    max_eq_left h, max_eq_left haδ, mul_div_mul_left _ _ ha.ne']

/-- Recomputing the denominator gives a locally constant forward shape loss. -/
theorem ordinary_slope (W : Fin M → Fin D → ℝ) (q : Fin B → ℝ)
    (h : ∀ k, δ < √(variance X k)) :
    HasDerivAt (fun a : ℝ => SWD.sliced (standardize (a • X) δ) W q) 0 1 := by
  have near : ∀ᶠ a : ℝ in nhds 1, ∀ k, δ < a * √(variance X k) := by
    refine Filter.eventually_all.mpr fun k => ?_
    exact (continuousAt_id.mul continuousAt_const).eventually
      (lt_mem_nhds (by simpa using h k : δ < (1 : ℝ) * √(variance X k)))
  refine (hasDerivAt_const 1 (SWD.sliced (standardize X δ) W q)).congr_of_eventuallyEq ?_
  filter_upwards [near, lt_mem_nhds (zero_lt_one : (0 : ℝ) < 1)] with a ha hp
  have e : standardize (a • X) δ = standardize X δ := by
    ext i k
    exact rescale X k hp (h k).le (ha k).le i
  rw [e]

/-- Pull back an arbitrary upstream gradient through one batch column. The first
derivative freezes its standard deviation at t, the second differentiates it. -/
theorem shape_pullback {Z : ℝ → Matrix (Fin B) (Fin D) ℝ} {t : ℝ} {u : Fin B → ℝ}
    (g : Fin B → ℝ) (hz : ∀ i, HasDerivAt (fun a => Z a i j) (u i) t)
    (hb : 0 < B) (hd : 0 < δ) (h : δ < √(variance (Z t) j)) :
    let x := (center (Z t))ᵀ j
    let s := √(variance (Z t) j)
    let d := s⁻¹ • (fun i => g i - (∑ k, g k) / B)
    let live := d - ((d ⬝ᵥ x) / (x ⬝ᵥ x)) • x
    HasDerivAt (fun a => (g ⬝ᵥ (center (Z a))ᵀ j) / s) (d ⬝ᵥ u) t ∧
    HasDerivAt (fun a => g ⬝ᵥ (standardize (Z a) δ)ᵀ j) (live ⬝ᵥ u) t ∧
    live ⬝ᵥ x = 0 := by
  intro x s d live
  let v := fun i => u i - (∑ k, u k) / B
  have hc (i) : HasDerivAt (fun a => (center (Z a))ᵀ j i) (v i) t :=
    (hz i).sub ((HasDerivAt.fun_sum fun k _ => hz k).div_const (B : ℝ))
  have hn := dot_slope (x := fun _ => g) (u := 0) (fun i => hasDerivAt_const t (g i)) hc
  rw [zero_dotProduct, zero_add] at hn
  have hs : 0 < s := hd.trans h
  have hv : 0 < variance (Z t) j := sqrt_pos.mp hs
  have hxx : x ⬝ᵥ x = s ^ 2 * B := by
    rw [show s ^ 2 = variance (Z t) j from sq_sqrt hv.le, variance, div_mul_cancel₀ _ (by positivity)]
    simp [dotProduct, x, sq]
  have hx : x ⬝ᵥ x ≠ 0 := hxx ▸ by positivity
  have du : d ⬝ᵥ u = (g ⬝ᵥ v) / s := by
    rw [smul_dotProduct, smul_eq_mul]
    simp only [v, dotProduct, sub_mul, mul_sub, sum_sub_distrib, ← mul_sum, ← sum_mul]
    ring
  have dx : d ⬝ᵥ x = (g ⬝ᵥ x) / s := by
    rw [smul_dotProduct, smul_eq_mul]
    simp [dotProduct, sub_mul, sum_sub_distrib, ← mul_sum, x, centered _ _ hb, div_eq_inv_mul]
  have xv : x ⬝ᵥ v = x ⬝ᵥ u := by
    simp [dotProduct, v, mul_sub, sum_sub_distrib, ← sum_mul, x, centered _ _ hb]
  refine ⟨du.symm ▸ hn.div_const s, ?_, ?_⟩
  · have hr := ((dot_slope hc hc).div_const (B : ℝ))
    simp only [show ∀ a, (center (Z a))ᵀ j ⬝ᵥ (center (Z a))ᵀ j / B = variance (Z a) j
      from fun a => by simp [variance, dotProduct, sq]] at hr
    have hr' := hr.sqrt hv.ne'
    have e := hn.fun_div hr' hs.ne'
    change HasDerivAt _ (((g ⬝ᵥ v) * s - (g ⬝ᵥ x) *
      (((v ⬝ᵥ x + x ⬝ᵥ v) / B) / (2 * s))) / s ^ 2) _ at e
    rw [dotProduct_comm v x, xv] at e
    unfold live
    rw [sub_dotProduct, du, dx, hxx, smul_dotProduct, smul_eq_mul]
    convert e.congr_of_eventuallyEq _ using 1
    · field_simp
      ring
    · filter_upwards [hr'.continuousAt.eventually (lt_mem_nhds h)] with a ha
      simp [standardize, std, max_eq_left ha.le, dotProduct, mul_div_assoc, sum_div]
  · unfold live
    rw [sub_dotProduct, smul_dotProduct _ x x, smul_eq_mul, div_mul_cancel₀ _ hx, sub_self]

/-- The scale penalty itself is flat below the numerical floor. -/
theorem scale_flat {s : ℝ} (hs : s < δ) :
    HasDerivAt (fun t => (max t δ - 1) ^ 2) 0 s := by
  simpa using (((LogCoupling.clipped (x := fun t => t) continuousAt_id hs).sub_const 1).fun_pow 2)

/-- VISReg terms, including the reduction over views. The anchor A is the
mean of the chosen global views. -/
def loss (Z : Fin V → Matrix (Fin B) (Fin D) ℝ) (A : Matrix (Fin B) (Fin D) ℝ)
    (W : Fin M → Fin D → ℝ) (q : Fin B → ℝ) (δ l ws wh wc : ℝ) : ℝ :=
  let inv := (∑ v, frobSq (Z v - A)) / (V * B * (D : ℝ))
  let scale := (∑ v, ∑ k, (std (Z v) k δ - 1) ^ 2) / (V * (D : ℝ))
  let shape := (∑ v, SWD.sliced (standardize (Z v) δ) W q) / V
  let location := (∑ v, ∑ k, meanRow (Z v) k ^ 2) / (V * (D : ℝ))
  (1 - l) * inv + l * (ws * scale + wh * shape + wc * location)

/-- Constant representations have the target grid's second moment as shape cost even with perfect alignment. -/
theorem collapse (hb : 0 < B) (hd : 0 < D) (hv : 0 < V) (hm : 0 < M) (he : 0 < δ)
    (W : Fin M → Fin D → ℝ) (q : Fin B → ℝ) (c : Fin D → ℝ) (l ws wh wc : ℝ) :
    let C : Matrix (Fin B) (Fin D) ℝ := of fun _ => c
    loss (fun _ : Fin V => C) C W q δ l ws wh wc =
      l * (ws * (δ - 1) ^ 2 + wh * ((∑ i, q i ^ 2) / B) + wc * ((∑ k, c k ^ 2) / D)) := by
  intro C
  have hμ (k : Fin D) : meanRow C k = c k := by
    simp [C, meanRow, show (B : ℝ) ≠ 0 by positivity]
  have hs (k : Fin D) : std C k δ = δ := by
    simp [std, variance, center, hμ, show ∀ i k, C i k = c k from fun _ _ => rfl, he.le]
  have hz : standardize C δ = 0 := by
    ext i k
    simp [standardize, center, hμ, show C i k = c k from rfl]
  have hz' : frobSq (C - C) = 0 := by simp [frobSq]
  simp only [loss, hz, hs, hμ, SWD.sliced_zero _ _ hm, hz',
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

end StableSSL.VISReg
