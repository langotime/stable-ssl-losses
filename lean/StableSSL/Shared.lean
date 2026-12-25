module

public import Mathlib.MeasureTheory.Constructions.HaarToSphere
public import Mathlib.MeasureTheory.Measure.WithDensity
public import Mathlib.MeasureTheory.Integral.Lebesgue.Markov
public import StableSSL.Common
public import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped ENNReal
open MeasureTheory MeasureTheory.Measure Metric Set

@[expose] public noncomputable section

namespace StableSSL.Shared

/-! Generalized polar change of variables for the independent radius in
Shared Gaussianization. Use a Euclidean space for Gaussian and chi laws. -/

section Law

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E]
  [BorelSpace E] [FiniteDimensional ℝ E] [Nontrivial E]

abbrev Radius := Ioi (0 : ℝ)

def draw (p : E × Radius) : E := p.2.val • p.1

omit [Nontrivial E] in
private theorem measurable_draw : Measurable (draw (E := E)) := by unfold draw; fun_prop

variable (μ : Measure E) [μ.IsAddHaarMeasure]

/-- Normalized surface measure, viewed as a probability law on the ambient space. -/
def uniform : Measure E :=
  (μ.toSphere univ)⁻¹ • μ.toSphere.map Subtype.val

instance : IsProbabilityMeasure (uniform μ) where
  measure_univ := by
    rw [uniform, smul_apply, map_apply measurable_subtypeVal MeasurableSet.univ,
      preimage_univ, smul_eq_mul, ENNReal.inv_mul_cancel
        (measure_univ_ne_zero.mpr (toSphere_ne_zero μ)) (measure_ne_top _ _)]

/-- Weight r^(D-1) dr by the radial density and surface area. -/
def radial (f : ℝ → ℝ≥0∞) : Measure Radius :=
  μ.toSphere univ • (volumeIoiPow (Module.finrank ℝ E - 1)).withDensity (fun r => f r.val)

private theorem polar_volume :
    (μ.toSphere.prod (volumeIoiPow (Module.finrank ℝ E - 1))).map
      (fun p => p.2.val • p.1.val) = μ := by
  let e := (homeomorphUnitSphereProd E).toMeasurableEquiv
  have h := MeasurePreserving.symm e (measurePreserving_homeomorphUnitSphereProd μ)
  have he := MeasurableEmbedding.subtypeVal (measurableSet_singleton (0 : E)).compl
  change map (Subtype.val ∘ e.symm) _ = _
  rw [← map_map he.measurable e.symm.measurable, h.map_eq, he.map_comap, Subtype.range_coe]
  exact restrict_eq_self_of_ae_mem (by simp [ae_iff])

theorem polar {f : ℝ → ℝ≥0∞} (hf : Measurable f) :
    ((uniform μ).prod (radial μ f)).map draw = μ.withDensity (fun x => f ‖x‖) := by
  let g (p : sphere (0 : E) 1 × Radius) := p.2.val • p.1.val
  have hg : Measurable g := by unfold g; fun_prop
  unfold uniform radial
  rw [prod_smul_left, prod_smul_right, smul_smul, ENNReal.inv_mul_cancel
    (measure_univ_ne_zero.mpr (toSphere_ne_zero μ)) (measure_ne_top _ _), one_smul]
  let ρ := volumeIoiPow (Module.finrank ℝ E - 1)
  let ν := ρ.withDensity (fun r => f r.val)
  have hmap := map_prod_map μ.toSphere ν measurable_subtypeVal (measurable_id (α := Radius))
  rw [map_id] at hmap
  rw [hmap, map_map measurable_draw (measurable_subtypeVal.prodMap measurable_id)]
  change map g (μ.toSphere.prod (ρ.withDensity (f ∘ Subtype.val))) = _
  rw [prod_withDensity_right (hf.comp measurable_subtypeVal)]
  ext s hs
  rw [map_apply hg hs, withDensity_apply _ (hg hs), withDensity_apply _ hs]
  conv_rhs => rw [← polar_volume μ]
  rw [setLIntegral_map hs (f := fun x : E => f ‖x‖) (hf.comp measurable_norm) hg]
  apply lintegral_congr
  intro p
  simp [g, norm_smul, Real.norm_eq_abs, abs_of_pos p.2.property,
    mem_sphere_zero_iff_norm.mp p.1.property]

omit [FiniteDimensional ℝ E] [Nontrivial E] [μ.IsAddHaarMeasure] in
theorem uniform_unit : ∀ᵐ x ∂uniform μ, ‖x‖ = 1 := by
  apply ae_smul_measure
  exact (ae_map_iff measurable_subtypeVal.aemeasurable (by measurability)).mpr
    (Filter.Eventually.of_forall fun x => mem_sphere_zero_iff_norm.mp x.property)

variable (ν : Measure E) [IsProbabilityMeasure ν] (ρ : Measure Radius) [IsProbabilityMeasure ρ]

omit [Nontrivial E] in
private theorem draw_norm (h : ∀ᵐ x ∂ν, ‖x‖ = 1) :
    (((ν.prod ρ).map draw).map (‖·‖)) = ρ.map Subtype.val := by
  rw [map_map measurable_norm measurable_draw]
  have hh : (‖·‖) ∘ draw =ᵐ[ν.prod ρ] Subtype.val ∘ Prod.snd := by
    filter_upwards [measurePreserving_fst.quasiMeasurePreserving.ae h] with z hz
    simp [draw, norm_smul, Real.norm_eq_abs, abs_of_pos z.2.property, hz]
  rw [map_congr hh, ← map_map measurable_subtypeVal measurable_snd, measurePreserving_snd.map_eq]

omit [Nontrivial E] [IsProbabilityMeasure ν] in
private theorem draw_direction (h : ∀ᵐ x ∂ν, ‖x‖ = 1) :
    (((ν.prod ρ).map draw).map (fun x => ‖x‖⁻¹ • x)) = ν := by
  rw [map_map (by fun_prop) measurable_draw]
  refine (map_congr ?_).trans measurePreserving_fst.map_eq
  filter_upwards [measurePreserving_fst.quasiMeasurePreserving.ae h] with z hz
  simp [draw, norm_smul, Real.norm_eq_abs, abs_of_pos z.2.property, hz, smul_smul,
    z.2.property.ne']

omit [Nontrivial E] in
/-- A centroid in the closed ball can only preserve the radius law by having
unit length almost surely. Use a bounded strictly decreasing test function. -/
theorem no_shrink (h : ∀ᵐ x ∂ν, ‖x‖ ≤ 1)
    (he : ((ν.prod ρ).map draw).map (‖·‖) = ρ.map Subtype.val) :
    ∀ᵐ x ∂ν, ‖x‖ = 1 := by
  let g (r : ℝ) := ENNReal.ofReal (Real.exp (-r))
  have hg : Measurable g := by unfold g; fun_prop
  have eq := congrArg (fun m : Measure ℝ => ∫⁻ r, g r ∂m) he
  rw [lintegral_map hg measurable_norm,
    lintegral_map (f := fun x : E => g ‖x‖) (hg.comp measurable_norm) measurable_draw,
    lintegral_map hg measurable_subtypeVal] at eq
  have ee : ∫⁻ z, g z.2.val ∂(ν.prod ρ) = ∫⁻ r : Radius, g r.val ∂ρ := by
    exact (measurePreserving_snd.lintegral_comp (hg.comp measurable_subtypeVal))
  have le : (fun z => g z.2.val) ≤ᵐ[ν.prod ρ] (fun z => g ‖draw z‖) := by
    filter_upwards [measurePreserving_fst.quasiMeasurePreserving.ae h] with z hz
    apply ENNReal.ofReal_le_ofReal
    rw [Real.exp_le_exp, neg_le_neg_iff, draw, norm_smul, Real.norm_eq_abs, abs_of_pos z.2.property]
    exact mul_le_of_le_one_right z.2.property.le hz
  have fin : (∫⁻ z, g z.2.val ∂(ν.prod ρ)) ≠ ⊤ := by
    apply ne_of_lt
    refine lt_of_le_of_lt (lintegral_mono (g := fun _ => 1) ?_) (by simp)
    exact fun z => ENNReal.ofReal_le_one.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr z.2.property.le))
  have a := ae_eq_of_ae_le_of_lintegral_le le fin
    (hg.comp (show Measurable (fun z : E × Radius => ‖draw z‖) by unfold draw; fun_prop)).aemeasurable
    (eq.trans ee.symm).le
  have b : ∀ᵐ z ∂(ν.prod ρ), ‖z.1‖ = 1 := by
    filter_upwards [a] with z hz
    have hn := (ENNReal.ofReal_eq_ofReal_iff (Real.exp_pos _).le (Real.exp_pos _).le).mp hz
    rw [Real.exp_eq_exp, neg_inj, draw, norm_smul, Real.norm_eq_abs, abs_of_pos z.2.property] at hn
    exact mul_left_cancel₀ z.2.property.ne' (hn.symm.trans (mul_one _).symm)
  simpa using (ae_map_iff measurable_fst.aemeasurable
    (show MeasurableSet {x : E | ‖x‖ = 1} by measurability)).mpr b

/-- With Euclidean volume and the normalizing constant c these give the
standard normal density and the chi radial law, respectively. -/
def bell (c r : ℝ) := ENNReal.ofReal (c * Real.exp (-(r ^ 2) / 2))

theorem gaussian_iff (c : ℝ) [IsProbabilityMeasure (μ.withDensity (fun x => bell c ‖x‖))]
    (h : ∀ᵐ x ∂ν, ‖x‖ ≤ 1) :
    let γ := μ.withDensity (fun x => bell c ‖x‖)
    let χ := radial μ (bell c)
    γ.map (‖·‖) = χ.map Subtype.val ∧
    ((ν.prod χ).map draw = γ ↔ ν = uniform μ) := by
  intro γ χ
  have hp : ((uniform μ).prod χ).map draw = γ :=
    polar μ (f := bell c) (by unfold bell; fun_prop)
  have : SFinite χ := by unfold χ radial; infer_instance
  have hχ : IsProbabilityMeasure χ := by
    have m : γ univ = 1 := measure_univ
    rw [← hp, map_apply measurable_draw MeasurableSet.univ,
      preimage_univ, ← univ_prod_univ, prod_prod] at m
    exact ⟨by simpa using m⟩
  have hn : γ.map (‖·‖) = χ.map Subtype.val := by
    rw [← hp, draw_norm _ _ (uniform_unit μ)]
  refine ⟨hn, fun he => ?_, fun e => e ▸ hp⟩
  have hu := no_shrink ν χ h (by rw [he, hn])
  rw [← draw_direction ν χ hu, he, ← hp, draw_direction _ _ (uniform_unit μ)]

end Law

open Finset
section Centroids

variable {V : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  (u : Fin V → F)

def centroid := (V : ℝ)⁻¹ • ∑ v, u v

private theorem total (hv : 0 < V) : ∑ v, u v = (V : ℝ) • centroid u := by
  rw [centroid, smul_smul, mul_inv_cancel₀ (by positivity), one_smul]

/-- Short rows and disagreement both reduce the radius. -/
theorem deficit (hv : 0 < V) :
    V * (1 - ‖centroid u‖ ^ 2) =
      ∑ v, (1 - ‖u v‖ ^ 2 + ‖u v - centroid u‖ ^ 2) := by
  simp only [norm_sub_sq_real, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_inner,
    total u hv, real_inner_smul_left, real_inner_self_eq_norm_sq, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

theorem agreement (hv : 0 < V) (hu : ∀ v, ‖u v‖ ≤ 1) :
    ‖centroid u‖ ≤ 1 ∧
      (‖centroid u‖ = 1 ↔ ∃ x, ‖x‖ = 1 ∧ ∀ v, u v = x) := by
  have short (v) : 0 ≤ 1 - ‖u v‖ ^ 2 := by nlinarith [norm_nonneg (u v), hu v]
  have pos (v) := add_nonneg (short v) (sq_nonneg ‖u v - centroid u‖)
  constructor
  · have h := sum_nonneg (s := Finset.univ) fun v _ => pos v
    rw [← deficit u hv] at h
    nlinarith [nonneg_of_mul_nonneg_right h (by positivity)]
  · constructor
    · intro h
      refine ⟨_, h, fun v => ?_⟩
      have e := (sum_eq_zero_iff_of_nonneg (fun i _ => pos i)).mp
        (by rw [← deficit u hv, h]; ring) v (mem_univ _)
      exact sub_eq_zero.mp (norm_eq_zero.mp (by nlinarith [short v]))
    · rintro ⟨x, hx, he⟩
      simp [centroid, he, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul,
        show (V : ℝ) ≠ 0 by positivity, hx]

/-- The all-anchor numerator of coherence for one object. -/
theorem pairs (hv : 0 < V) :
    (∑ i, ∑ j ∈ Finset.univ.erase i, inner ℝ (u j) (u i)) =
      V ^ 2 * ‖centroid u‖ ^ 2 - ∑ i, ‖u i‖ ^ 2 := by
  rw [sum_excluding_self Finset.univ (fun i j => inner ℝ (u j) (u i))]
  simp only [← sum_inner, ← inner_sum, real_inner_self_eq_norm_sq, total u hv,
    norm_smul, Real.norm_eq_abs, Nat.abs_cast, mul_pow]

/-- Shared all-view batch mean subtracted by SharedGaussianizationLoss(center_views=True). -/
def allViewMean {B : ℕ} (z : Fin V → Fin B → F) : F :=
  ((V : ℝ) * (B : ℝ))⁻¹ • ∑ v, ∑ b, z v b

def centerAllViews {B : ℕ} (z : Fin V → Fin B → F) (v : Fin V) (b : Fin B) : F :=
  z v b - allViewMean z

/-- Adding any constant offset c to all views and objects cancels identically under center_views=True. -/
theorem centered_shift_invariant {B : ℕ} (z : Fin V → Fin B → F) (c : F)
    (hv : 0 < V) (hb : 0 < B) (v : Fin V) (b : Fin B) :
    centerAllViews (fun v' b' => z v' b' + c) v b = centerAllViews z v b := by
  have hvb : (V : ℝ) * (B : ℝ) ≠ 0 := by positivity
  have hm : allViewMean (fun v' b' => z v' b' + c) = allViewMean z + c := by
    unfold allViewMean
    simp only [sum_add_distrib, sum_const, card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, smul_add, smul_smul]
    rw [inv_mul_cancel₀ hvb, one_smul]
  simp only [centerAllViews, hm, add_sub_add_right_eq_sub]

/-- A constant collapse z(v, b) = c centers identically to zero, eliminating nonzero constant fixed points. -/
theorem centered_constant_zero {B : ℕ} (c : F)
    (hv : 0 < V) (hb : 0 < B) (v : Fin V) (b : Fin B) :
    centerAllViews (fun (_ : Fin V) (_ : Fin B) => c) v b = 0 := by
  have h := centered_shift_invariant (fun (_ : Fin V) (_ : Fin B) => (0 : F)) c hv hb v b
  simpa [centerAllViews, allViewMean] using h

/-- Shared all-view centering preserves view agreement: identical views of object b stay identical. -/
theorem centered_preserves_agreement {B : ℕ} (z : Fin V → Fin B → F) (b : Fin B) (x : F)
    (h : ∀ v, z v b = x) (v : Fin V) :
    centerAllViews z v b = x - allViewMean z := by
  simp [centerAllViews, h v]

end Centroids

section CoordinateStandardization

variable {V B D : ℕ}

/-- Coordinate-wise all-view batch mean for tensors `Fin V → Fin B → Fin D → ℝ`. -/
def coordMean (z : Fin V → Fin B → Fin D → ℝ) (j : Fin D) : ℝ :=
  ((V : ℝ) * (B : ℝ))⁻¹ * ∑ v, ∑ b, z v b j

/-- Coordinate-wise centered views. -/
def coordCenter (z : Fin V → Fin B → Fin D → ℝ) (v : Fin V) (b : Fin B) (j : Fin D) : ℝ :=
  z v b j - coordMean z j

/-- Coordinate-wise all-view batch variance. -/
def coordVar (z : Fin V → Fin B → Fin D → ℝ) (j : Fin D) : ℝ :=
  ((V : ℝ) * (B : ℝ))⁻¹ * ∑ v, ∑ b, (coordCenter z v b j) ^ 2

/-- Idealized zero-epsilon per-channel all-view standardization. -/
def coordStandardize (z : Fin V → Fin B → Fin D → ℝ) (v : Fin V) (b : Fin B) (j : Fin D) : ℝ :=
  coordCenter z v b j / Real.sqrt (coordVar z j)

/-- Idealized (zero-epsilon) all-view per-channel standardization is strictly invariant to
per-channel positive affine transforms `z v b j ↦ a j * z v b j + c j` (a j > 0).
In PyTorch, adding `std_eps_rel * mean(var) + 1e-16` makes global positive scaling
approximately invariant when `mean(var) ≫ 1e-16` and alters the shared floor under
independent per-channel scaling. -/
theorem standardized_affine_invariant (z : Fin V → Fin B → Fin D → ℝ)
    (a c : Fin D → ℝ) (ha : ∀ j, 0 < a j) (hv : 0 < V) (hb : 0 < B)
    (v : Fin V) (b : Fin B) (j : Fin D) :
    coordStandardize (fun v' b' j' => a j' * z v' b' j' + c j') v b j =
      coordStandardize z v b j := by
  have hvb : (V : ℝ) * (B : ℝ) ≠ 0 := by positivity
  have hm : coordMean (fun v' b' j' => a j' * z v' b' j' + c j') j = a j * coordMean z j + c j := by
    unfold coordMean
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, ← Finset.mul_sum]
    field_simp [hvb]
  have hc : ∀ v' b', coordCenter (fun v'' b'' j' => a j' * z v'' b'' j' + c j') v' b' j =
      a j * coordCenter z v' b' j := by
    intro v' b'
    unfold coordCenter
    rw [hm]
    ring
  have hvar : coordVar (fun v' b' j' => a j' * z v' b' j' + c j') j = (a j) ^ 2 * coordVar z j := by
    unfold coordVar
    simp only [hc, mul_pow, ← Finset.mul_sum]
    ring
  unfold coordStandardize
  rw [hc v b, hvar, Real.sqrt_mul (sq_nonneg (a j)), Real.sqrt_sq (le_of_lt (ha j))]
  exact mul_div_mul_left (coordCenter z v b j) (Real.sqrt (coordVar z j)) (ne_of_gt (ha j))

/-- Identical views of object b remain identical after per-channel standardization. -/
theorem standardized_preserves_agreement (z : Fin V → Fin B → Fin D → ℝ) (b : Fin B)
    (x : Fin D → ℝ) (h : ∀ v, z v b = x) (v : Fin V) (j : Fin D) :
    coordStandardize z v b j = (x j - coordMean z j) / Real.sqrt (coordVar z j) := by
  simp [coordStandardize, coordCenter, h v]

end CoordinateStandardization
end StableSSL.Shared
