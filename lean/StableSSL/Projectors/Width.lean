module

public import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
public import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.LinearAlgebra.Dimension.Free

/-! Output width for linear recovery and the price of suppressing a subspace. -/
open LinearMap Submodule
open scoped InnerProductSpace

@[expose] public noncomputable section
namespace StableSSL.Projectors

variable {E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [FiniteDimensional ℝ E] [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [FiniteDimensional ℝ F]

/-- Project away N orthogonally. -/
def reject (N : Submodule ℝ E) : E →ₗ[ℝ] E := Nᗮ.starProjection.toLinearMap

theorem reject_eq_zero (N : Submodule ℝ E) (x : E) :
    reject N x = 0 ↔ x ∈ N := by
  change Nᗮ.starProjection x = 0 ↔ _
  rw [starProjection_orthogonal_val, sub_eq_zero, eq_comm, starProjection_eq_self_iff]

/-- The sine of the smallest principal angle lower-bounds the retained fraction.
This formulation also covers the zero signal space. -/
def separated (S N : Submodule ℝ E) (c : ℝ) : Prop :=
  ∀ s : S, c * ‖s‖ ≤ ‖reject N s‖

/-- Exact recovery means R(s+n)=s. The output space S has minimal dimension.
The inverse is defined on the range, extended by orthogonal projection. -/
theorem decoder (S N : Submodule ℝ E) (hd : Disjoint S N) :
    ∃ R : E →ₗ[ℝ] S, (∀ s : S, R s = s) ∧ (∀ n ∈ N, R n = 0) ∧
      ∀ c, separated S N c → ∀ x, c * ‖R x‖ ≤ ‖x‖ := by
  let A := (reject N).comp S.subtype
  have hi : Function.Injective A := by
    rw [← ker_eq_bot, LinearMap.ker_eq_bot']
    intro s hs
    exact Subtype.ext (Submodule.disjoint_def.mp hd s s.property
      ((reject_eq_zero N s).mp hs))
  let e := LinearEquiv.ofInjective A hi
  let P := A.range.orthogonalProjectionOnto
  let R := e.symm.toLinearMap.comp (P.toLinearMap.comp (reject N))
  refine ⟨R, ?_, ?_, ?_⟩
  · intro s
    change e.symm (P (e s : E)) = s
    rw [show P (e s : E) = e s from orthogonalProjectionOnto_mem_subspace_eq_self (e s)]
    exact e.symm_apply_apply s
  · intro n hn
    change e.symm (P (reject N n)) = 0
    rw [(reject_eq_zero _ _).mpr hn, map_zero, map_zero]
  · intro c hc x
    apply (hc (R x)).trans
    change ‖A (e.symm (P (reject N x)))‖ ≤ ‖x‖
    rw [LinearEquiv.ofInjective_symm_apply]
    exact (A.range.norm_starProjection_apply_le _).trans (Nᗮ.norm_starProjection_apply_le x)

omit [FiniteDimensional ℝ F] in
/-- Matching lower bound for any head with at least unit gain on S. -/
theorem necessary_gain (S N : Submodule ℝ E) (W : E →ₗ[ℝ] F)
    (hn : ∀ n ∈ N, W n = 0) (hs : ∀ s : S, ‖s‖ ≤ ‖W s‖)
    {c : ℝ} (hc : 0 ≤ c) (hb : ∀ x, c * ‖W x‖ ≤ ‖x‖) :
    separated S N c := by
  intro s
  have e : W (reject N s) = W s := by
    change W (Nᗮ.starProjection s) = W s
    rw [starProjection_orthogonal_val, map_sub, starProjection_apply, hn _ (N.orthogonalProjectionOnto s).property,
      sub_zero]
  have h := hb (reject N s)
  rw [e] at h
  exact (mul_le_mul_of_nonneg_left (hs s) hc).trans h

/-- No assumption of orthogonality. Quantification is over all signal vectors. -/
theorem width_iff (S N : Submodule ℝ E) (D : ℕ) :
    (∃ W : E →ₗ[ℝ] (Fin D → ℝ), (∀ n ∈ N, W n = 0) ∧
      Function.Injective (W.comp S.subtype)) ↔
    Disjoint S N ∧ Module.finrank ℝ S ≤ D := by
  constructor
  · rintro ⟨W, hn, hi⟩
    refine ⟨Submodule.disjoint_def.mpr ?_, ?_⟩
    · intro x hx hy
      have e : (⟨x,hx⟩ : S) = 0 := hi (by simpa using hn x hy)
      exact congrArg Subtype.val e
    · simpa using finrank_le_finrank_of_injective hi
  · rintro ⟨hd, hw⟩
    obtain ⟨R, hr, hn, _⟩ := decoder S N hd
    obtain ⟨L, hl⟩ := (finrank_le_iff_exists_linearMap (R := ℝ) (M := S)
      (M' := Fin D → ℝ)).mp (by simpa using hw)
    refine ⟨L.comp R, fun n h => by simp [hn n h], ?_⟩
    have h : (L.comp R).comp S.subtype = L := by ext x; simp [hr]
    rwa [h]

/-- Sharp conditioning tradeoff. No prior separation assumption. -/
theorem stable_iff (S N : Submodule ℝ E) {c : ℝ} (hc : 0 < c) :
    (∃ R : E →ₗ[ℝ] S, (∀ s : S, R s = s) ∧ (∀ n ∈ N, R n = 0) ∧
      ∀ x, c * ‖R x‖ ≤ ‖x‖) ↔ separated S N c := by
  constructor
  · rintro ⟨R, hr, hn, hb⟩
    exact necessary_gain S N R hn (fun s => le_of_eq (congrArg norm (hr s)).symm) hc.le hb
  · intro hs
    have hd : Disjoint S N := by
      apply Submodule.disjoint_def.mpr
      intro x hx hy
      have h : c * ‖x‖ ≤ ‖reject N x‖ := hs ⟨x,hx⟩
      rw [(reject_eq_zero N x).mpr hy, norm_zero] at h
      exact norm_le_zero_iff.mp (nonpos_of_mul_nonpos_right h hc)
    obtain ⟨R, hr, hn, hb⟩ := decoder S N hd
    exact ⟨R, hr, hn, hb c hs⟩

omit [FiniteDimensional ℝ E] in
theorem recovery_error (S N : Submodule ℝ E) (R : E →ₗ[ℝ] S)
    (hr : ∀ s : S, R s = s) (hn : ∀ n ∈ N, R n = 0)
    {c : ℝ} (hb : ∀ x, c * ‖R x‖ ≤ ‖x‖)
    (s : S) (n e : E) (h : n ∈ N) :
    c * ‖R (s.val + n + e) - s‖ ≤ ‖e‖ := by
  rw [map_add, map_add, hr, hn _ h, add_zero, add_sub_cancel_left]
  exact hb e

theorem unit_gain_iff (S N : Submodule ℝ E) :
    separated S N 1 ↔ S ≤ Nᗮ := by
  constructor
  · intro h x hx
    apply (mem_iff_norm_starProjection Nᗮ x).mpr
    exact le_antisymm (Nᗮ.norm_starProjection_apply_le x)
      (by simpa [reject] using h ⟨x, hx⟩)
  · intro h s
    rw [one_mul, show reject N ↑s = ↑s from starProjection_eq_self_iff.mpr (h s.property)]
    exact le_rfl

/-- The stability bound is realizable at minimal Euclidean output width. -/
theorem minimal_coordinates (S N : Submodule ℝ E) {c : ℝ} (hc : 0 < c)
    (h : separated S N c) :
    ∃ W : E →ₗ[ℝ] EuclideanSpace ℝ (Fin (Module.finrank ℝ S)),
      (∀ n ∈ N, W n = 0) ∧ (∀ s : S, ‖W s‖ = ‖s‖) ∧ ∀ x, c * ‖W x‖ ≤ ‖x‖ := by
  obtain ⟨R, hr, hn, hb⟩ := (stable_iff S N hc).mpr h
  let e := (stdOrthonormalBasis ℝ S).repr
  refine ⟨e.toLinearEquiv.toLinearMap.comp R, ?_, ?_, ?_⟩
  · intro n h
    change e (R n) = 0
    rw [hn n h, map_zero]
  · intro s
    change ‖e (R s)‖ = ‖s‖
    rw [hr, e.norm_map]
  · intro x
    change c * ‖e (R x)‖ ≤ ‖x‖
    rw [e.norm_map]
    exact hb x

end StableSSL.Projectors
