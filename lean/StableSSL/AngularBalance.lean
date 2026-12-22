module

public import StableSSL.Angular
public import StableSSL.Gradients
import Mathlib.Probability.Independence.Integration
import Mathlib.Analysis.InnerProductSpace.Projection.Reflection
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Angular Log-MMD. Exact tangent forces and an iid model for their relative scale. -/
open Finset Real MeasureTheory ProbabilityTheory

@[expose] public noncomputable section

namespace StableSSL.Angular

variable {B D V : ℕ} {κ : ℝ}

/-- Off-diagonal estimate, before adding the diagonal or clipping. -/
def offMean (κ c : ℝ) (X : Fin B → Fin D → ℝ) :=
  (∑ i, ∑ j ∈ univ.erase i, kernel κ (X i) (X j)) / (B * ((B : ℝ) - 1)) - c

theorem damping (X : Fin B → Fin D → ℝ) (hb : 2 ≤ B) (hx : ∀ i, X i ⬝ᵥ X i = 1)
    (c ε : ℝ) :
    raw κ c X + ε = ((B : ℝ) - 1) / B * (offMean κ c X + (1 - c + B * ε) / (B - 1 : ℝ)) := by
  have h : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  have diag (i) : kernel κ (X i) (X i) = 1 := by simp [kernel, hx]
  unfold raw offMean
  rw [sum_excluding_self univ (fun i j => kernel κ (X i) (X j))]
  simp only [diag, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

theorem log_damping (X : Fin B → Fin D → ℝ) (hb : 2 ≤ B) (hx : ∀ i, X i ⬝ᵥ X i = 1)
    (hd : 0 < D) (hk : 0 ≤ κ) {ε : ℝ} (he : 0 < ε) :
    let c := baseline D κ
    log (raw κ c X + ε) = log (((B : ℝ) - 1) / B) +
      log (offMean κ c X + (1 - c + B * ε) / (B - 1 : ℝ)) := by
  intro c
  have h : 1 < (B : ℝ) := by exact_mod_cast (show 1 < B by omega)
  have hpos := add_pos_of_nonneg_of_pos (raw_nonneg X (by omega) hk hx hd) he
  rw [damping X hb hx c ε] at hpos ⊢
  exact log_mul (by positivity) (right_ne_zero_of_mul hpos.ne')

/-- One projected pair. At κ = 0 this also gives the alignment contribution. -/
def force (κ : ℝ) (x y : Fin D → ℝ) := kernel κ x y • (y - (x ⬝ᵥ y) • x)

theorem force_sq {x y : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (hy : y ⬝ᵥ y = 1) :
    force κ x y ⬝ᵥ force κ x y = (1 - (x ⬝ᵥ y)^2) * kernel (2*κ) x y := by
  simp only [force, smul_dotProduct, dotProduct_smul, sub_dotProduct, dotProduct_sub,
    hx, hy, dotProduct_comm y x, smul_eq_mul, kernel, exp_add, two_mul, add_mul]
  ring

private theorem tangent {x h : Fin D → ℝ} (ht : h ⬝ᵥ x = 0) (y : Fin D → ℝ) :
    h ⬝ᵥ force κ x y = kernel κ x y * (h ⬝ᵥ y) := by
  simp [force, dotProduct_smul, dotProduct_sub, ht]

/-- A path tangent to the unit sphere. Both orders of each pair contribute. -/
theorem raw_slope {X : ℝ → Fin B → Fin D → ℝ} {H : Fin B → Fin D → ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun a => X a i j) (H i j) t)
    (ht : ∀ i, H i ⬝ᵥ X t i = 0) (c : ℝ) :
    HasDerivAt (fun a => raw κ c (X a))
      (∑ i, H i ⬝ᵥ ((2*κ / (B : ℝ)^2) • ∑ j ∈ univ.erase i, force κ (X t i) (X t j))) t := by
  let f (i j) := kernel κ (X t i) (X t j) * (H i ⬝ᵥ X t j)
  have pair (i j) : HasDerivAt (fun a => kernel κ (X a i) (X a j))
      (κ * (f i j + f j i)) t := by
    have e := (((dot_slope (x := fun a => X a i) (y := fun a => X a j)
      (h i) (h j)).sub_const 1).const_mul κ).exp
    convert e using 1
    · rfl
    unfold f kernel
    rw [dotProduct_comm (X t j) (X t i), dotProduct_comm (H j) (X t i)]
    ring
  have hd := ((HasDerivAt.fun_sum (u := univ) fun i _ =>
    HasDerivAt.fun_sum (u := univ) fun j _ => pair i j).div_const ((B : ℝ)^2)).sub_const c
  convert hd using 1
  · rfl
  have he (i) : (∑ j ∈ univ.erase i, H i ⬝ᵥ force κ (X t i) (X t j)) = ∑ j, f i j := by
    simp [tangent (ht i), sum_erase_eq_sub (mem_univ i), f, ht]
  simp only [dotProduct_smul, smul_eq_mul, dotProduct_sum, he, ← mul_sum, sum_add_distrib]
  rw [sum_comm (f := fun i j => f j i)]
  ring

def anchor (G : Finset (Fin V)) (v : Fin V) : ℝ := if v ∈ G then 1 else 0

def weight (G : Finset (Fin V)) (v u : Fin V) := anchor G v + anchor G u

private theorem anchor_sum (G : Finset (Fin V)) (f : Fin V → ℝ) :
    ∑ v, anchor G v * f v = ∑ v ∈ G, f v := by
  simp [anchor, ite_mul]

/-- Collect both roles of a row in the shared coherence derivative. -/
theorem coherence_tangent (G : Finset (Fin V)) (X H : Fin V → Fin D → ℝ)
    (ht : ∀ v, H v ⬝ᵥ X v = 0) :
    (∑ u ∈ G, ∑ v ∈ univ.erase u, (H v ⬝ᵥ X u + X v ⬝ᵥ H u)) =
      ∑ v, H v ⬝ᵥ ∑ u ∈ univ.erase v, weight G v u • force 0 (X v) (X u) := by
  rw [sum_excluding_self G (fun u v => H v ⬝ᵥ X u + X v ⬝ᵥ H u)]
  simp only [dotProduct_comm (X _) (H _), ht, zero_add, sum_const_zero, sub_zero,
    dotProduct_sum, dotProduct_smul, smul_eq_mul, tangent (ht _), kernel, zero_mul,
    exp_zero, one_mul]
  simp only [ht, zero_add, sub_zero, sum_erase_eq_sub (mem_univ _), mul_zero, weight, add_mul,
    sum_add_distrib, ← mul_sum, anchor_sum]
  rw [add_comm, sum_comm (t := G)]

/-- Sum of squared pair weights for a single view. -/
def q (G : Finset (Fin V)) (v : Fin V) := ∑ u ∈ univ.erase v, weight G v u ^ 2

theorem q_row (G : Finset (Fin V)) (v : Fin V) :
    q G v = if v ∈ G then (V : ℝ) + 3 * G.card - 4 else G.card := by
  have ha : ∑ u, anchor G u = (G.card : ℝ) := by simpa using anchor_sum G (fun _ => 1)
  have sq (u) : anchor G u ^ 2 = anchor G u := by simp [anchor]
  unfold q weight
  rw [sum_erase_eq_sub (mem_univ v)]
  simp only [add_sq, sq, sum_add_distrib, ← mul_sum, ha, sum_const, nsmul_eq_mul,
    card_univ, Fintype.card_fin]
  by_cases hv : v ∈ G <;> simp [anchor, hv]
  ring

theorem q_mean (G : Finset (Fin V)) :
    (∑ v, q G v) / V = 2 * G.card * ((V : ℝ) + G.card - 2) / V := by
  have row (v) : q G v = G.card + anchor G v * ((V : ℝ) + 2 * G.card - 4) := by
    by_cases h : v ∈ G <;> simp [q_row, anchor, h]
    ring
  simp only [row, sum_add_distrib, anchor_sum, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem weight_sum (G : Finset (Fin V)) (v : Fin V) :
    (∑ u ∈ univ.erase v, weight G v u) =
      if v ∈ G then (V : ℝ) + G.card - 2 else G.card := by
  have ha : ∑ u, anchor G u = (G.card : ℝ) := by simpa using anchor_sum G (fun _ => 1)
  rw [sum_erase_eq_sub (mem_univ v)]
  simp only [weight, sum_add_distrib, ha, sum_const, nsmul_eq_mul, card_univ, Fintype.card_fin]
  by_cases h : v ∈ G <;> simp [anchor, h]
  ring

section Random

open Metric MeasureTheory.Measure
open scoped InnerProductSpace

local notation "E" => EuclideanSpace ℝ (Fin D)
local notation "S" => sphere (0 : E) 1

def surface : Measure S :=
  let σ := (volume : Measure E).toSphere
  (σ Set.univ)⁻¹ • σ

private theorem unit (y : S) : y.val.ofLp ⬝ᵥ y.val.ofLp = 1 := by
  have h := real_inner_self_eq_norm_sq y.val
  rw [EuclideanSpace.inner_eq_star_dotProduct] at h
  simpa using h

/-- Reflect the tangent coordinate while leaving the anchor and kernel fixed. -/
theorem force_mean {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (d : Fin D) :
    (∫ y : S, force κ x y.val.ofLp d ∂surface (D := D)) = 0 := by
  let a : E := WithLp.toLp 2 x
  let b : E := WithLp.toLp 2 (Pi.single d 1 - x d • x)
  let f := (ℝ ∙ b)ᗮ.reflection
  have ha : f a = a := by
    apply Submodule.reflection_mem_subspace_eq_self
    rw [Submodule.mem_orthogonal_singleton_iff_inner_right]
    simp [a, b, EuclideanSpace.inner_eq_star_dotProduct, dotProduct_sub, dotProduct_smul, hx]
  have hb : f b = -b := Submodule.reflection_orthogonalComplement_singleton_eq_neg b
  let g : S → S := fun z => ⟨f z, by simp⟩
  have hg : Measurable g := by unfold g; fun_prop
  have hm : Measure.map g (surface (D := D)) = surface (D := D) := by
    unfold surface
    rw [Measure.map_smul _ hg.aemeasurable, sphere_map]
  let F (y : S) := force κ x y.val.ofLp d
  have symm (z : S) : F (g z) = -F z := by
    have e := f.inner_map_map z.val a
    have h := f.inner_map_map z.val b
    rw [ha] at e
    rw [hb, inner_neg_right] at h
    simp [a, b, EuclideanSpace.inner_eq_star_dotProduct, sub_dotProduct, smul_dotProduct] at e h
    simp [F, force, kernel, g, e]
    rw [e] at h
    linear_combination -exp (κ * (x ⬝ᵥ z.val.ofLp - 1)) * h
  have eq : (∫ z, F z ∂surface (D := D)) = -(∫ z, F z ∂surface (D := D)) := by
    conv_lhs => rw [← hm, integral_map hg.aemeasurable (by
      unfold F force kernel dotProduct; fun_prop)]
    simp_rw [symm, integral_neg]
  change (∫ z, F z ∂surface (D := D)) = 0
  linarith

/-- A common anchor is fixed. Integrate only the independent neighbors.
This covers raw repulsion and (at κ = 0) arbitrary global/local alignment weights. -/
theorem iid_force_sq {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (hd : 0 < D) (hk : 0 ≤ κ)
    (s : Finset (Fin B)) (w : Fin B → ℝ) :
    let F := fun (z : Fin B → S) => ∑ i ∈ s, w i • force κ x (z i).val.ofLp
    (∫ z, F z ⬝ᵥ F z ∂Measure.pi (fun _ => surface)) =
      (∑ i ∈ s, w i ^ 2) * (((D : ℝ) - 1) / D * baseline (D+2) (2*κ)) := by
  intro F
  let μ : Fin B → Measure S := fun _ => surface
  have hp : IsProbabilityMeasure (surface (D := D)) := (surface_spherical hd).1
  have : ∀ i, IsProbabilityMeasure (μ i) := fun _ => hp
  let f (z : S) := force κ x z.val.ofLp
  have hc : Continuous f := by unfold f force kernel dotProduct; fun_prop
  have eval (i : Fin B) (g : S → ℝ) (hg : Continuous g) :
      (∫ z : Fin B → S, g (z i) ∂Measure.pi μ) = ∫ y, g y ∂surface := by
    have h := measurePreserving_eval μ i
    exact (integral_map h.measurable.aemeasurable hg.aestronglyMeasurable).symm.trans
      (by rw [h.map_eq])
  have off (i j : Fin B) (hij : i ≠ j) :
      (∫ z : Fin B → S, f (z i) ⬝ᵥ f (z j) ∂Measure.pi μ) = 0 := by
    unfold dotProduct
    rw [integral_finsetSum _ (fun d _ => Continuous.integrable_of_hasCompactSupport
      (by fun_prop) (HasCompactSupport.of_compactSpace _))]
    refine sum_eq_zero fun d _ => ?_
    let g (y : S) := f y d
    have hg : Continuous g := by unfold g; fun_prop
    have ind := iIndepFun_pi (μ := μ) (X := fun _ => g) (fun _ => hg.aemeasurable)
    have e := (ind.indepFun hij).integral_fun_mul_eq_mul_integral
      (hg.comp (continuous_apply i)).aestronglyMeasurable
      (hg.comp (continuous_apply j)).aestronglyMeasurable
    rw [e, eval i g hg, show (∫ y, g y ∂surface) = 0 from force_mean hx d, zero_mul]
  have diag (i : Fin B) :
      (∫ z : Fin B → S, f (z i) ⬝ᵥ f (z i) ∂Measure.pi μ) =
        ((D : ℝ) - 1) / D * baseline (D+2) (2*κ) := by
    rw [eval i (fun y => f y ⬝ᵥ f y) (by unfold dotProduct; fun_prop)]
    simp_rw [f, force_sq hx (unit _)]
    exact tangent_expectation (μ := surface) (by positivity) hd (by fun_prop) unit (surface_spherical hd).2 hx
  have hi (i j : Fin B) : Integrable (fun z : Fin B → S =>
      w i * (w j * (f (z i) ⬝ᵥ f (z j)))) (Measure.pi μ) :=
    Continuous.integrable_of_hasCompactSupport (by unfold dotProduct; fun_prop)
      (HasCompactSupport.of_compactSpace _)
  change (∫ z : Fin B → S, (∑ i ∈ s, w i • f (z i)) ⬝ᵥ (∑ i ∈ s, w i • f (z i))
    ∂Measure.pi μ) = _
  simp only [sum_dotProduct]
  simp only [dotProduct_sum]
  simp only [smul_dotProduct]
  simp only [dotProduct_smul, smul_eq_mul]
  rw [integral_finsetSum s (fun i _ => integrable_finsetSum s fun j _ => hi i j), sum_mul]
  refine sum_congr rfl fun i h => ?_
  rw [integral_finsetSum s (fun j _ => hi i j), sum_eq_single_of_mem i h]
  · rw [integral_const_mul, integral_const_mul, diag, sq, mul_assoc]
  · intro j _ hji
    rw [integral_const_mul, integral_const_mul, off i j hji.symm, mul_zero, mul_zero]

/-- Exact conditional RMS over all other objects of one view. -/
theorem raw_rms {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (hd : 0 < D) (hk : 0 ≤ κ) (i : Fin B) :
    let F := fun (z : Fin B → S) =>
      (2*κ / (B : ℝ)^2) • ∑ j ∈ univ.erase i, force κ x (z j).val.ofLp
    √(∫ z, F z ⬝ᵥ F z ∂Measure.pi (fun _ => surface)) =
      2*κ * √(((B : ℝ) - 1) * (((D : ℝ) - 1) / D * baseline (D+2) (2*κ))) / B^2 := by
  have hb : 1 ≤ B := Nat.succ_le_of_lt (Fin.pos i)
  have h := iid_force_sq hx hd hk (univ.erase i) (fun _ => 2*κ / (B : ℝ)^2)
  dsimp only
  simp only [← Finset.smul_sum, sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ _),
    card_univ, Fintype.card_fin, Nat.cast_sub hb, Nat.cast_one] at h
  rw [h, mul_comm ((B : ℝ) - 1), mul_assoc, sqrt_mul (sq_nonneg _), sqrt_sq (by positivity)]
  ring

/-- Alignment uses the same law with unit kernel and the two roles of each view. -/
theorem alignment_sq {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1) (hd : 0 < D)
    (G : Finset (Fin V)) (v : Fin V) :
    let F := fun (z : Fin V → S) => ∑ u ∈ univ.erase v, weight G v u • force 0 x (z u).val.ofLp
    (∫ z, F z ⬝ᵥ F z ∂Measure.pi (fun _ => surface)) = q G v * (((D : ℝ) - 1) / D) := by
  have h := iid_force_sq hx hd (le_refl (0 : ℝ)) (univ.erase v) (weight G v)
  have h0 : baseline (D+2) 0 = 1 := by
    have hh : 0 < D+2 := by omega
    have hp : IsProbabilityMeasure (surface (D := D+2)) := (surface_spherical hh).1
    have e := uniform_expectation (μ := surface) (le_refl (0 : ℝ)) hh
      (by fun_prop) unit (surface_spherical hh).2
      (x := Pi.single (⟨0, hh⟩ : Fin (D+2)) 1) (by simp)
    simpa [kernel] using e.symm
  simpa [q, h0] using h

end Random

/-- The mixed terms survive for distinct views with the same pairwise cosine ρ. -/
theorem matched_sq {x : Fin D → ℝ} (hx : x ⬝ᵥ x = 1)
    (y : Fin V → Fin D → ℝ) (s : Finset (Fin V)) (w : Fin V → ℝ) (ρ : ℝ)
    (h : ∀ i ∈ s, x ⬝ᵥ y i = ρ)
    (hy : ∀ i ∈ s, ∀ j ∈ s, y i ⬝ᵥ y j = if i = j then 1 else ρ) :
    let F := ∑ i ∈ s, w i • force 0 x (y i)
    F ⬝ᵥ F = (1-ρ) * ((∑ i ∈ s, w i ^ 2) + ρ * (∑ i ∈ s, w i)^2) := by
  have pair (i) (hi : i ∈ s) (j) (hj : j ∈ s) :
      (w i • force 0 x (y i)) ⬝ᵥ (w j • force 0 x (y j)) =
      (1-ρ) * ((if i = j then w i ^ 2 else 0) + ρ * w i * w j) := by
    simp only [force, kernel, zero_mul, exp_zero, one_smul, smul_dotProduct, dotProduct_smul,
      sub_dotProduct, dotProduct_sub, dotProduct_comm (y i) x, hx, h i hi, h j hj,
      hy i hi j hj, smul_eq_mul]
    split
    · subst j; ring
    · ring
  dsimp only
  rw [sum_dotProduct]
  simp_rw [dotProduct_sum]
  calc
    _ = ∑ i ∈ s, ∑ j ∈ s, (1-ρ) * ((if i = j then w i ^ 2 else 0) + ρ * w i * w j) :=
      sum_congr rfl fun i hi => sum_congr rfl fun j hj => pair i hi j hj
    _ = _ := by
      simp only [← mul_sum, sum_add_distrib, sum_ite_eq, ← sum_mul, sq]
      simp [mul_assoc]

/-- Substitute fixed denominators I₀ and E[R]+ε into the two RMS norms. -/
theorem proxy_ratio (b v g I₀ p κ A Q τ c ε : ℝ) (hb : 0 < b) :
    (p / v * (2*κ * √((b-1)*A) / b^2) / ((1-c)/b + ε)) /
      (√(Q*τ) / (2*b*g*(v-1)) / I₀) =
    (4*p*κ*g*(v-1)*I₀ / (v*√(Q*τ))) * √((b-1)*A) / (1-c+b*ε) := by
  rw [div_add' _ _ _ hb.ne']
  simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
  field_simp
  ring

/-- With all views global and I₀ = 1/2, q̄ = 4(V-1). -/
theorem all_global (v p κ τ : ℝ) (hv : 1 < v) (ht : 0 < τ) :
    4*p*κ*v*(v-1)*(1/2) / (v * √(4*(v-1)*τ)) = p*κ*√((v-1)/τ) := by
  rw [sqrt_mul (by positivity), sqrt_mul (by norm_num), sqrt_div (by positivity),
    show √(4 : ℝ) = 2 by rw [show (4 : ℝ) = 2^2 by norm_num, sqrt_sq (by norm_num)]]
  field_simp
  rw [sq_sqrt (by positivity)]
  ring

/-- The numerator n is held fixed. A binding lower bound prevents equality. -/
theorem balance (b c n εmin : ℝ) (hb : 0 < b) (hn : 0 < n) :
    let e := (n - (1-c)) / b
    let r := n / (1-c + b * max εmin e)
    (εmin ≤ e → r = 1) ∧ (e < εmin → r < 1) := by
  dsimp only
  constructor
  · intro he
    rw [max_eq_right he, mul_div_cancel₀ _ hb.ne', add_sub_cancel, div_self hn.ne']
  · intro he
    rw [max_eq_left he.le]
    have h := (div_lt_iff₀ hb).mp he
    exact (div_lt_one (by nlinarith)).mpr (by nlinarith)

end StableSSL.Angular
