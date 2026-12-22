module

public import StableSSL.Shrinkage
public import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Rectangular MMSE optimization for a fixed regularized pair. -/
open Matrix Finset Real StableSSL.Covariance

@[expose] public noncomputable section

namespace StableSSL.Projectors.RatioTrace

variable {n D : ℕ}

abbrev Head (n D : ℕ) := Matrix (Fin n) (Fin D) ℝ

def cost (N T : Mat n) (P : Head n D) :=
  mmse (Pᵀ * N * P) (Pᵀ * T * P)

theorem admissible {T : Mat n} (ht : T.PosDef) (P : Head n D) :
    IsUnit (Pᵀ * T * P).det ↔ Function.Injective P.mulVec := by
  rw [← Matrix.isUnit_iff_isUnit_det]
  constructor
  · intro h x y e
    apply Matrix.mulVec_injective_iff_isUnit.mpr h
    simp only [← mulVec_mulVec, e]
  · intro h
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      (ht.conjTranspose_mul_mul_same h).isUnit

def leverage (A : Head n D) := A * (Aᵀ * A)⁻¹ * Aᵀ

private theorem proj_nonneg (B : Mat n) (hs : Bᵀ = B) (hi : B * B = B) (i : Fin n) :
    0 ≤ B i i := by
  have e : Bᵀ * B = B := by rw [hs, hi]
  rw [← e, Matrix.mul_apply]
  exact sum_nonneg fun j _ => mul_self_nonneg _

theorem leverage_bounds (A : Head n D) (ha : IsUnit (Aᵀ * A).det) :
    (∀ i, leverage A i i ∈ Set.Icc (0 : ℝ) 1) ∧ (leverage A).trace = D := by
  have hs : (leverage A)ᵀ = leverage A := by
    simp only [leverage, transpose_mul, transpose_nonsing_inv, transpose_transpose,
      Matrix.mul_assoc]
  have hi : leverage A * leverage A = leverage A := by
    unfold leverage
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Aᵀ, ← Matrix.mul_assoc Aᵀ,
      mul_nonsing_inv _ ha, Matrix.one_mul]
  have hc : (1 - leverage A) * (1 - leverage A) = 1 - leverage A := by
    rw [Matrix.mul_sub, mul_one, Matrix.sub_mul, hi, one_mul, sub_self, sub_zero]
  constructor
  · intro i
    refine ⟨proj_nonneg _ hs hi i, ?_⟩
    simpa [sub_nonneg] using proj_nonneg _ (by rw [transpose_sub, transpose_one, hs]) hc i
  · rw [leverage, trace_mul_cycle, mul_nonsing_inv _ ha, trace_one, Fintype.card_fin]

theorem weighted (a : Fin n → ℝ) (A : Head n D) :
    cost (diagonal a) 1 A = (∑ i, a i * leverage A i i) / D := by
  unfold cost mmse
  rw [Matrix.mul_one, trace_mul_cycle', ← Matrix.mul_assoc, ← Matrix.mul_assoc,
    trace_mul_comm]
  simp only [trace, leverage, diag_apply, diagonal_mul]

/-- Threshold form avoids any tie-breaking convention. -/
theorem best_weights (a w : Fin n → ℝ) (e : Fin D ↪ Fin n) (μ : ℝ)
    (lo : ∀ j, a (e j) ≤ μ) (hi : ∀ i ∉ univ.image e, μ ≤ a i)
    (hw : ∀ i, w i ∈ Set.Icc (0 : ℝ) 1) (total : ∑ i, w i = D) :
    ∑ j, a (e j) ≤ ∑ i, a i * w i := by
  let J := univ.image e
  have cut : ∑ i, (if i ∈ J then a i - μ else 0) ≤ ∑ i, (a i - μ) * w i := by
    apply sum_le_sum
    intro i _
    split
    next hin =>
      obtain ⟨j, _, rfl⟩ := mem_image.mp hin
      nlinarith [(hw (e j)).2, lo j]
    next hout => exact mul_nonneg (sub_nonneg.mpr (hi i hout)) (hw i).1
  rw [sum_ite_mem, univ_inter, sum_image e.injective.injOn, sum_sub_distrib] at cut
  simp only [sub_mul, sum_sub_distrib, ← Finset.mul_sum, total, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul] at cut
  linarith

def pick (e : Fin D ↪ Fin n) : Head n D := of fun i j => if i = e j then 1 else 0

theorem picked (e : Fin D ↪ Fin n) (a : Fin n → ℝ) :
    (pick e)ᵀ * diagonal a * pick e = diagonal (a ∘ e) := by
  ext i j
  simp [Matrix.mul_apply, pick, diagonal_apply, mul_ite,
    e.injective.eq_iff, eq_comm]
  split <;> simp_all

theorem pick_gram (e : Fin D ↪ Fin n) : (pick e)ᵀ * pick e = 1 := by
  simpa [Function.comp_def] using picked e (fun _ => 1)
/-- A total-orthonormal basis that diagonalizes noise. -/
structure BasisPair (N T C : Mat n) (a : Fin n → ℝ) : Prop where
  total : Cᵀ * T * C = 1
  fraction : Cᵀ * N * C = diagonal a

theorem reparam {N T C : Mat n} {a : Fin n → ℝ} (b : BasisPair N T C a)
    (A : Head n D) :
    (C * A)ᵀ * T * (C * A) = Aᵀ * A ∧ cost N T (C * A) = cost (diagonal a) 1 A := by
  have eq (M : Mat n) : (C * A)ᵀ * M * (C * A) = Aᵀ * (Cᵀ * M * C) * A := by
    simp only [transpose_mul, Matrix.mul_assoc]
  simp only [cost, eq, b.total, b.fraction, Matrix.mul_one, and_self]

theorem minimum {N T C : Mat n} {a : Fin n → ℝ} (b : BasisPair N T C a)
    (e : Fin D ↪ Fin n) (μ : ℝ) (lo : ∀ j, a (e j) ≤ μ)
    (hi : ∀ i ∉ univ.image e, μ ≤ a i) :
    (C * pick e)ᵀ * T * (C * pick e) = 1 ∧
    cost N T (C * pick e) = (∑ j, a (e j)) / D ∧
    ∀ P : Head n D, IsUnit (Pᵀ * T * P).det → (∑ j, a (e j)) / D ≤ cost N T P := by
  obtain ⟨ht, hc⟩ := reparam b (pick e)
  refine ⟨ht.trans (pick_gram e), hc.trans ?_, ?_⟩
  · simp [cost, mmse, pick_gram, picked, trace_diagonal]
  intro P hp
  have hC : IsUnit C.det := by
    apply isUnit_of_mul_isUnit_right (x := (Cᵀ * T).det)
    rw [← det_mul, b.total, det_one]
    exact isUnit_one
  let A := C⁻¹ * P
  have hP : P = C * A := by
    simp only [A, ← Matrix.mul_assoc, mul_nonsing_inv _ hC, Matrix.one_mul]
  rw [hP, (reparam b A).1] at hp
  rw [hP, (reparam b A).2, weighted]
  obtain ⟨hw, he⟩ := leverage_bounds A hp
  exact div_le_div_of_nonneg_right (best_weights a (fun i => leverage A i i) e μ lo hi hw he)
    (Nat.cast_nonneg _)

/-- Start from noise N=L Lᵀ. U diagonalizes the whitened signal. -/
theorem generalized {L S : Mat n} (hl : IsUnit L.det) (hs : S.PosSemidef) :
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    let N := L * Lᵀ
    ∃ C : Mat n, S * C = N * C * diagonal γ ∧
      BasisPair N (N + S) C (fun i => (1 + γ i)⁻¹) := by
  intro γ N
  let h := (whiten_psd L hs).isHermitian
  let U : Mat n := h.eigenvectorUnitary
  have hu : Uᵀ * U = 1 := by
    simpa only [U, Unitary.coe_star, star_eq_conjTranspose, conjTranspose_eq_transpose_of_trivial]
      using Unitary.coe_star_mul_self h.eigenvectorUnitary
  have hd : L⁻¹ * S * L⁻¹ᵀ = U * diagonal γ * Uᵀ := by
    simpa only [Unitary.conjStarAlgAut_apply, star_eq_conjTranspose,
      conjTranspose_eq_transpose_of_trivial, RCLike.ofReal_real_eq_id, Function.id_comp]
      using h.spectral_theorem
  let R := L⁻¹ᵀ * U
  have hn : N * R = L * U := by
    have e : Lᵀ * L⁻¹ᵀ = 1 := by rw [← transpose_mul, nonsing_inv_mul _ hl, transpose_one]
    simp only [N, R, Matrix.mul_assoc, ← Matrix.mul_assoc Lᵀ, e, one_mul]
  have hR : Rᵀ * N * R = 1 := by
    rw [Matrix.mul_assoc, hn]
    simp only [R, transpose_mul, transpose_transpose, Matrix.mul_assoc,
      ← Matrix.mul_assoc L⁻¹, nonsing_inv_mul _ hl, one_mul, hu]
  have he : S * R = N * R * diagonal γ := by
    rw [hn]
    have eq := congrArg (fun M => L * M * U) hd
    simp only [← Matrix.mul_assoc, mul_nonsing_inv _ hl, one_mul] at eq
    simpa only [R, Matrix.mul_assoc, hu, mul_one] using eq
  let a := fun i => (1 + γ i)⁻¹
  let W := diagonal fun i => √(a i)
  have hp (i) : 0 < 1 + γ i := add_pos_of_pos_of_nonneg zero_lt_one
    ((whiten_psd L hs).eigenvalues_nonneg i)
  have hw : W * W = diagonal a := by
    simp only [W, diagonal_mul_diagonal]
    congr 1
    funext i
    rw [← sq, Real.sq_sqrt (inv_nonneg.mpr (hp i).le)]
  have comm : diagonal γ * W = W * diagonal γ := by
    simp only [W, diagonal_mul_diagonal, mul_comm]
  have eq : S * (R * W) = N * (R * W) * diagonal γ := by
    rw [← Matrix.mul_assoc, he, Matrix.mul_assoc _ (diagonal γ), comm]
    simp only [Matrix.mul_assoc]
  have frac : (R * W)ᵀ * N * (R * W) = diagonal a := by
    rw [transpose_mul, Matrix.mul_assoc, Matrix.mul_assoc, ← Matrix.mul_assoc Rᵀ N, ← Matrix.mul_assoc (Rᵀ * N) R,
      hR, one_mul, show Wᵀ = W from diagonal_transpose _, hw]
  refine ⟨R * W, eq, ?_, frac⟩
  rw [Matrix.mul_assoc, Matrix.add_mul, eq, Matrix.mul_add, ← Matrix.mul_assoc, frac,
    ← Matrix.mul_assoc, ← Matrix.mul_assoc, frac, diagonal_mul_diagonal, diagonal_add,
    ← diagonal_one]
  congr 1
  funext i
  dsimp [a]
  have := hp i
  field_simp
/-- Sort the noise fractions and take a prefix of any positive admissible length. -/
theorem sorted_minimum {L S : Mat n} (hl : IsUnit L.det) (hs : S.PosSemidef)
    (hd : 0 < D) (hdn : D ≤ n) :
    let γ := (whiten_psd L hs).isHermitian.eigenvalues
    let N := L * Lᵀ
    let a := fun i => (1 + γ i)⁻¹
    let e := (Fin.castLEEmb hdn).trans (Tuple.sort a).toEmbedding
    let m := (∑ j, a (e j)) / D
    ∃ C : Mat n, S * C = N * C * diagonal γ ∧
      (C * pick e)ᵀ * (N + S) * (C * pick e) = 1 ∧
      cost N (N + S) (C * pick e) = m ∧
      ∀ P : Head n D, IsUnit (Pᵀ * (N + S) * P).det → m ≤ cost N (N + S) P := by
  intro γ N a e m
  obtain ⟨C, eq, b⟩ := generalized hl hs
  let k : Fin n := ⟨D - 1, by omega⟩
  have mono := Tuple.monotone_sort a
  refine ⟨C, eq, minimum b e (a (Tuple.sort a k)) ?_ ?_⟩
  · intro j
    apply mono (a := Fin.castLE hdn j) (b := k)
    change j.val ≤ D - 1
    omega
  · intro i hi
    obtain ⟨j, rfl⟩ := (Tuple.sort a).surjective i
    apply mono (a := k) (b := j)
    change D - 1 ≤ j.val
    by_contra! h
    exact hi (mem_image.mpr ⟨⟨j.val, by omega⟩, mem_univ _, rfl⟩)

/-- Adding the next noise fraction can only increase the best mean.
The exact increment vanishes precisely when the new value equals that mean. -/
theorem extra_mode (a : Fin D → ℝ) (x : ℝ) (hd : 0 < D) (hx : ∀ i, a i ≤ x) :
    let m := (∑ i, a i) / D
    ((∑ i, a i) + x) / (D + 1 : ℝ) - m = (x - m) / (D + 1 : ℝ) ∧
      m ≤ ((∑ i, a i) + x) / (D + 1 : ℝ) := by
  intro m
  have hm : m ≤ x := by
    apply (div_le_iff₀ (by positivity : 0 < (D : ℝ))).mpr
    simpa [mul_comm] using sum_le_sum (s := univ) (fun i _ => hx i)
  have eq : ((∑ i, a i) + x) / (D + 1 : ℝ) - m = (x - m) / (D + 1 : ℝ) := by
    unfold m
    field_simp
    ring
  exact ⟨eq, sub_nonneg.mp (eq.symm ▸ div_nonneg (sub_nonneg.mpr hm) (by positivity))⟩

theorem extra_tie (a : Fin D → ℝ) (x : ℝ) (hd : 0 < D) (hx : ∀ i, a i ≤ x) :
    ((∑ i, a i) + x) / (D + 1 : ℝ) = (∑ i, a i) / D ↔ ∀ i, a i = x := by
  have h := Finset.sum_eq_sum_iff_of_le (s := univ) (fun i _ => hx i)
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mem_univ,
    forall_const] at h
  rw [← h]
  field_simp
  constructor <;> intro he <;> linarith

/-- W=I, S=diag(1,0). Rescale the first column by two, then recompute
the isotropic target and relative jitter. Only the first mode has signal.
The comparison is strict with *either* positive regularizer. -/
theorem refit (α j : ℝ) (ha : α ∈ Set.Icc (0 : ℝ) 1) (hj : 0 ≤ j)
    (hp : 0 < α + j) :
    let u := (1 - α) * 4 + α * (5 / 2) + j * (5 / 2)
    (u / (u + 4) + 1) / 2 < ((1 + j) / (1 + j + 1) + 1) / 2 := by
  intro u
  have hu : 0 < u := by unfold u; linarith [ha.2]
  gcongr (?_ + 1) / 2
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  unfold u
  nlinarith

end StableSSL.Projectors.RatioTrace
