module

public import StableSSL.Shared
public import StableSSL.SWD
public import StableSSL.Gradients
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open MeasureTheory Finset Matrix

@[expose] public noncomputable section

namespace StableSSL.Shared

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def half (x y : E) := centroid ![x, y]

theorem half_eq (x y : E) : half x y = (2 : ℝ)⁻¹ • (x + y) := by
  simp [half, centroid, Fin.sum_univ_two]

theorem half_energy (x y : E) :
    ‖half x y‖ ^ 2 = (‖x‖ ^ 2 + 2 * inner ℝ x y + ‖y‖ ^ 2) / 4 := by
  rw [half_eq, norm_smul, mul_pow, norm_add_sq_real]
  norm_num
  ring

private theorem same (x : E) : half x x = x := by
  rw [half_eq, ← two_smul ℝ, smul_smul, inv_mul_cancel₀ (by norm_num), one_smul]

section Law

variable [MeasurableSpace E] [BorelSpace E] [FiniteDimensional ℝ E] [Nontrivial E]
  {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
  (μ : Measure E) [μ.IsAddHaarMeasure]
  (c : ℝ) [IsProbabilityMeasure (μ.withDensity (fun x => bell c ‖x‖))]

/-- The endpoints need not be independent. Independence of the radius is
encoded by the product law. -/
theorem edge_iff (x y : Ω → E) (hx : Measurable x) (hy : Measurable y)
    (hb : ∀ᵐ w ∂P, ‖x w‖ ≤ 1 ∧ ‖y w‖ ≤ 1) :
    (((P.map fun w => half (x w) (y w)).prod (radial μ (bell c))).map draw =
      μ.withDensity (fun z => bell c ‖z‖)) ↔ x =ᵐ[P] y ∧ P.map x = uniform μ := by
  let f (w : Ω) := half (x w) (y w)
  have hf : Measurable f := by simp only [f, half_eq]; fun_prop
  have h : ∀ᵐ w ∂P, ‖f w‖ ≤ 1 ∧ (‖f w‖ = 1 → x w = y w) := by
    filter_upwards [hb] with w hw
    have a := agreement ![x w, y w] (by decide) (by
      intro i
      fin_cases i
      · exact hw.1
      · exact hw.2)
    refine ⟨a.1, fun he => ?_⟩
    obtain ⟨z, _, hz⟩ := a.2.mp he
    exact (hz 0).trans (hz 1).symm
  have le : ∀ᵐ z ∂P.map f, ‖z‖ ≤ 1 :=
    (ae_map_iff hf.aemeasurable (by measurability)).mpr (h.mono fun _ hw => hw.1)
  have ident (e : x =ᵐ[P] y) : P.map f = P.map x := by
    apply Measure.map_congr
    filter_upwards [e] with w hw
    exact (congrArg (half (x w)) hw.symm).trans (same _)
  rw [(gaussian_iff μ (P.map f) c le).2]
  constructor
  · intro hu
    have unit : ∀ᵐ z ∂P.map f, ‖z‖ = 1 := hu.symm ▸ uniform_unit μ
    have e : x =ᵐ[P] y := by
      filter_upwards [h, (ae_map_iff hf.aemeasurable (by measurability)).mp unit] with w hw he
      exact hw.2 he
    exact ⟨e, (ident e).symm.trans hu⟩
  · rintro ⟨e, hu⟩
    exact (ident e).trans hu

/-- Edges may be listed in either orientation. A root edge rules out the
vacuous singleton graph. Countability gives one common event of agreement. -/
theorem graph_iff {I : Type*} [Countable I] (G : I → I → Prop) {a b : I} (hab : G a b)
    (connected : ∀ i, Relation.EqvGen G a i)
    (u : I → Ω → E) (hm : ∀ i, Measurable (u i)) (hb : ∀ i, ∀ᵐ w ∂P, ‖u i w‖ ≤ 1) :
    (∀ i j, G i j →
      ((P.map fun w => half (u i w) (u j w)).prod (radial μ (bell c))).map draw =
        μ.withDensity (fun z => bell c ‖z‖)) ↔
      (∀ᵐ w ∂P, ∀ i, u i w = u a w) ∧ P.map (u a) = uniform μ ∧
        (∀ᵐ w ∂P, ‖u a w‖ = 1) := by
  have one (i j : I) := edge_iff P μ c _ _ (hm i) (hm j) ((hb i).and (hb j))
  simp_rw [one]
  constructor
  · intro h
    have root := (h a b hab).2
    have unit : ∀ᵐ z ∂P.map (u a), ‖z‖ = 1 := root.symm ▸ uniform_unit μ
    refine ⟨ae_all_iff.mpr ?_, root, (ae_map_iff (hm a).aemeasurable (by measurability)).mp unit⟩
    have path (i j : I) (p : Relation.EqvGen G i j) : u i =ᵐ[P] u j := by
      induction p with
      | rel i j e => exact (h i j e).1
      | refl => exact Filter.EventuallyEq.rfl
      | symm _ _ _ ih => exact ih.symm
      | trans _ _ _ _ _ ih ij => exact ih.trans ij
    exact fun i => (path a i (connected i)).symm
  · rintro ⟨e, hu, _⟩ i j _
    have eq (k) : u k =ᵐ[P] u a := ae_all_iff.mp e k
    exact ⟨(eq i).trans (eq j).symm, (Measure.map_congr (eq i)).trans hu⟩

end Law

/-- Conditional on a fixed centroid. Only the radial second moment is needed. -/
theorem radial_energy (x : E) (ρ : Measure Radius) {D : ℝ} (hd : 0 < D)
    (hr : (∫ r : Radius, r.val ^ 2 ∂ρ) = D) :
    (∫ r : Radius, ‖draw (x, r)‖ ^ 2 ∂ρ) / D = ‖x‖ ^ 2 := by
  simp only [draw, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, integral_mul_const, hr]
  field_simp

variable {V : ℕ} (u : Fin V → E)

def meanPair (f : Fin V → Fin V → ℝ) :=
  (∑ i, ∑ j ∈ univ.erase i, f i j) / (V * (V - 1 : ℝ))

theorem energy (hv : 2 ≤ V) (hu : ∀ i, ‖u i‖ = 1) :
    let ρ := meanPair fun i j => inner ℝ (u j) (u i)
    ‖centroid u‖ ^ 2 = (1 + (V - 1 : ℝ) * ρ) / V ∧
    meanPair (fun i j => ‖half (u j) (u i)‖ ^ 2) = (1 + ρ) / 2 := by
  have h : (1 : ℝ) < V := by exact_mod_cast hv
  have h0 : (V : ℝ) ≠ 0 := by linarith
  have h1 : (V : ℝ) - 1 ≠ 0 := by linarith
  dsimp only [meanPair]
  constructor
  · rw [pairs u (by omega)]
    simp only [hu, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  · have card (i : Fin V) : ((univ.erase i).card : ℝ) = V - 1 := by
      rw [card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin,
        Nat.cast_sub (by omega), Nat.cast_one]
    simp only [half_energy, hu, one_pow, ← sum_div, sum_add_distrib, ← mul_sum,
      sum_const, nsmul_eq_mul, card, card_univ, Fintype.card_fin]
    field_simp
    ring

/-- Squared norm of a centroid gradient pulled back through a single row
of the above-floor normalization Jacobian (`LogCoupling.normalize_slope`).
Use scale = 1 / (number of pooled rows * raw row norm). -/
theorem pullback_energy (x g : E) (hx : ‖x‖ = 1) (scale : ℝ) :
    ‖scale • (g - inner ℝ g x • x)‖ ^ 2 =
      scale ^ 2 * (‖g‖ ^ 2 - inner ℝ g x ^ 2) := by
  rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, norm_sub_sq_real,
    real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, hx]
  ring

/-- Any finite collection of edge, slice and quadrature terms. -/
theorem ep_flat {N B : ℕ} (x : Fin N → Fin B → ℝ) (t w : Fin N → ℝ) :
    HasDerivAt (fun a : ℝ => ∑ i, w i * SIGReg.raw (a • x i) (t i)) 0 0 := by
  simpa using HasDerivAt.fun_sum (u := univ) (fun i _ =>
    ((SIGReg.zero_slope (x i) (t i)).2.const_mul (w i)))

/-- One nonconstant slice suffices, even if all other slices are constant.
Apply to the rows R_b c_b of any edge or the full centroid. -/
theorem swd_descent {B D M : ℕ} (q : Fin B → ℝ) (hq : StrictMono q) (h0 : ∑ i, q i = 0)
    (X : Matrix (Fin B) (Fin D) ℝ) (W : Fin M → Fin D → ℝ)
    {m : Fin M} {i j : Fin B} (hne : (X *ᵥ W m) i ≠ (X *ᵥ W m) j) :
    ∃ s < 0, HasDerivWithinAt (fun a : ℝ => SWD.sliced (a • X) W q) s (Set.Ici 0) 0 := by
  have hm : 0 < M := Nat.zero_lt_of_lt m.isLt
  have hb : (0 : ℝ) < B := by exact_mod_cast Nat.zero_lt_of_lt i.isLt
  refine ⟨_, ?_, SWD.right_slope_zero q X W hm⟩
  apply mul_neg_of_neg_of_pos (by norm_num)
  apply div_pos _ (by positivity)
  refine sum_pos' (fun k _ => div_nonneg
    (SWD.sorted_corr_nonneg (Tuple.monotone_sort _) hq.monotone h0) hb.le) ⟨m, mem_univ _, ?_⟩
  apply div_pos _ hb
  exact SWD.sorted_corr_pos (Tuple.monotone_sort _) hq h0
    (i₀ := (Tuple.sort (X *ᵥ W m)).symm i) (j₀ := (Tuple.sort (X *ᵥ W m)).symm j)
    (by simpa using hne)

/-- A unit-RMS sorted slice with B=2 can strictly prefer contraction.
Use q = Φ⁻¹(2/3) for the library grid. -/
theorem finite_shrink (q : ℝ) (hq : q ∈ Set.Ioo (0 : ℝ) 1) :
    SWD.cost ![-q, q] ![-q, q] < SWD.cost ![-1, 1] ![-q, q] := by
  simp [SWD.cost, Fin.sum_univ_two]
  nlinarith [sq_pos_of_pos (sub_pos.mpr hq.2)]

/-- Scale risk on the nonnegative ray. If the grid mean square p is
below one, the nonnegative risk at unit scale already forces t < 1.
The grid bound and sorted correlation sign are inputs. -/
theorem scale_bias (p t : ℝ) (hp : p < 1) (ht : 0 < t)
    (hn : ∀ a : ℝ, 0 ≤ a → 0 ≤ p - 2 * a * t + a ^ 2) :
    let risk := fun a : ℝ => p - 2 * a * t + a ^ 2
    t ∈ Set.Ioo (0 : ℝ) 1 ∧ risk t < risk 1 ∧
      ∀ a : ℝ, 0 ≤ a → risk a - risk t = (a - t) ^ 2 := by
  intro risk
  have hu : t < 1 := by linarith [hn 1 zero_le_one]
  refine ⟨⟨ht, hu⟩, ?_, fun a _ => ?_⟩
  · dsimp [risk]
    nlinarith [sq_pos_of_pos (sub_pos.mpr hu)]
  · dsimp [risk]
    ring

end StableSSL.Shared
