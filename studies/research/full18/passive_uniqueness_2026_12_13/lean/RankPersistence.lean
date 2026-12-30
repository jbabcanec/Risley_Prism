import Ranks
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Analytic.Uniqueness
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Topology.Instances.Matrix
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Topology.Instances.Real.Lemmas

/-! Persistence of the actual two certified limiting minors under perturbation. -/
open Filter Matrix Topology
namespace Wedge.Persistence
open Wedge.Minor

noncomputable def target (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => (entry n i.val j.val).value

noncomputable def padded {n : ℕ} (x : Fin n → ℝ) (i : ℕ) : ℝ :=
  if h : i < n then x ⟨i,h⟩ else 0

private theorem as_sum (n : ℕ) (f : ℕ → ℝ) :
    sumN n f = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp [sumN]
  | succ n ih => rw [sumN, ih, Finset.sum_range_succ]

theorem mulVec_target {n : ℕ} (x : Fin n → ℝ) (i : Fin n) :
    (target n).mulVec x i = observe n (padded x) i.val := by
  rw [observe, as_sum, ← Fin.sum_univ_eq_sum_range]
  simp only [Matrix.mulVec, dotProduct, target, Matrix.of_apply, padded, dif_pos (Fin.isLt _)]

theorem matrix_injective {n : ℕ}
    (cert : ∀ x y : ℕ → ℝ, (∀ j, j < n → observe n x j = observe n y j) →
      ∀ i, i < n → x i = y i) :
    Function.Injective (target n).mulVec := by
  intro x y eq
  have same (j : ℕ) (hj : j < n) : observe n (padded x) j = observe n (padded y) j := by
    have h := congrFun eq ⟨j,hj⟩
    rw [mulVec_target, mulVec_target] at h
    exact h
  funext i
  have h := cert _ _ same i.val i.isLt
  simpa only [padded, dif_pos i.isLt] using h

theorem rank33 : Function.Injective (target 33).mulVec :=
  matrix_injective Case33.full_column_rank

theorem rank18 : Function.Injective (target 18).mulVec :=
  matrix_injective Case18.full_column_rank

theorem stable {n : ℕ} (base : Function.Injective (target n).mulVec)
    (A : ℝ → Matrix (Fin n) (Fin n) ℝ)
    (limit : ∀ i j, Tendsto (fun t => A t i j) (𝓝[>] (0 : ℝ)) (𝓝 (target n i j))) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), Function.Injective (A t).mulVec := by
  have hdet : (target n).det ≠ 0 :=
    isUnit_iff_ne_zero.mp ((target n).isUnit_iff_isUnit_det.mp
      (Matrix.mulVec_injective_iff_isUnit.mp base))
  have ha : Tendsto A (𝓝[>] (0 : ℝ)) (𝓝 (target n)) :=
    tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr (limit i)
  have continuous : Continuous (fun M : Matrix (Fin n) (Fin n) ℝ => M.det) :=
    continuous_id.matrix_det
  have td : Tendsto (fun t => (A t).det) (𝓝[>] (0 : ℝ)) (𝓝 (target n).det) :=
    (continuous.tendsto _).comp ha
  exact (td.eventually_ne hdet).mono fun t h =>
    Matrix.mulVec_injective_iff_isUnit.mpr
      ((A t).isUnit_iff_isUnit_det.mpr (isUnit_iff_ne_zero.mpr h))

theorem both_persist
    (A : ℝ → Matrix (Fin 33) (Fin 33) ℝ)
    (B : ℝ → Matrix (Fin 18) (Fin 18) ℝ)
    (ha : ∀ i j, Tendsto (fun t => A t i j) (𝓝[>] (0 : ℝ)) (𝓝 (target 33 i j)))
    (hb : ∀ i j, Tendsto (fun t => B t i j) (𝓝[>] (0 : ℝ)) (𝓝 (target 18 i j))) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ),
      Function.Injective (A t).mulVec ∧ Function.Injective (B t).mulVec :=
  (stable rank33 A ha).and (stable rank18 B hb)

#print axioms rank33
#print axioms rank18
#print axioms both_persist

section Analytic
variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] {U : Set E} {n : ℕ}
local notation "Sq" => Matrix (Fin n) (Fin n) ℝ

private theorem detAnalytic (M : E → Sq)
    (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) U) :
    AnalyticOnNhd ℝ (fun z => (M z).det) U := by
  let f := fun (σ : Equiv.Perm (Fin n)) (i : Fin n) (z : E) => M z (σ i) i
  let term := fun (σ : Equiv.Perm (Fin n)) (z : E) =>
    ((Equiv.Perm.sign σ : ℤ) : ℝ) * (∏ i : Fin n, f σ i) z
  have a (σ : Equiv.Perm (Fin n)) : AnalyticOnNhd ℝ (term σ) U :=
    analyticOnNhd_const.mul (Finset.analyticOnNhd_prod (f := f σ) Finset.univ
      (fun i _ => entries (σ i) i))
  have e : (fun z => (M z).det) = ∑ σ, term σ := by
    funext z
    simp only [Matrix.det_apply', Finset.sum_apply, term, Finset.prod_apply, f]
  rw [e]
  exact Finset.analyticOnNhd_sum _ (fun σ _ => a σ)

/-- Analytic continuation propagates a single successful witness to an
open dense rank locus on an open connected parameter chart. -/
theorem generic_rank (op : IsOpen U) (conn : IsPreconnected U)
    (M : E → Sq) (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) U)
    (witness : ∃ z ∈ U, Function.Injective (M z).mulVec) :
    let G := {z ∈ U | Function.Injective (M z).mulVec}
    IsOpen G ∧ U ⊆ closure G := by
  have ana := detAnalytic M entries
  have iffdet (z : E) : Function.Injective (M z).mulVec ↔ (M z).det ≠ 0 :=
    Matrix.mulVec_injective_iff_isUnit.trans
      ((M z).isUnit_iff_isUnit_det.trans isUnit_iff_ne_zero)
  constructor
  · apply isOpen_iff_mem_nhds.mpr
    intro z hz
    have hc := (ana z hz.1).continuousAt
    exact (eventually_mem_set.mpr (op.mem_nhds hz.1)).and
      ((hc.tendsto.eventually_ne ((iffdet z).mp hz.2)).mono (fun x h => (iffdet x).mpr h))
  · intro z hz
    rw [mem_closure_iff_frequently]
    by_contra bad
    have miss := not_frequently.mp bad
    have ev : (fun x => (M x).det) =ᶠ[𝓝 z] (fun _ => (0 : ℝ)) := by
      filter_upwards [op.mem_nhds hz, miss] with x hx no
      exact Classical.byContradiction (fun ne => no ⟨hx, (iffdet x).mpr ne⟩)
    obtain ⟨y,hy,r⟩ := witness
    exact ((iffdet y).mp r)
      (ana.eqOn_of_preconnected_of_eventuallyEq analyticOnNhd_const conn hz ev hy)

/-- The minors can be expressed in a varying column chart along a path.
The limiting rank forces both square factors to have full rank nearby. -/
theorem generic_from_limit (op : IsOpen U) (conn : IsPreconnected U)
    (cert : Function.Injective (target n).mulVec)
    (M : E → Sq) (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) U)
    (path : ℝ → E) (change : ℝ → Sq)
    (valid : ∀ᶠ t in 𝓝[>] (0 : ℝ), path t ∈ U)
    (lim : ∀ i j, Tendsto (fun t => (M (path t) * change t) i j)
      (𝓝[>] (0 : ℝ)) (𝓝 (target n i j))) :
    let G := {z ∈ U | Function.Injective (M z).mulVec}
    IsOpen G ∧ U ⊆ closure G := by
  apply generic_rank op conn M entries
  obtain ⟨t, ht, hk⟩ := (valid.and (stable cert (fun t => M (path t) * change t) lim)).exists
  refine ⟨path t,ht,?_⟩
  have hd := (M (path t) * change t).isUnit_iff_isUnit_det.mp
    (Matrix.mulVec_injective_iff_isUnit.mp hk)
  rw [Matrix.det_mul, isUnit_iff_ne_zero] at hd
  exact Matrix.mulVec_injective_iff_isUnit.mpr
    ((M (path t)).isUnit_iff_isUnit_det.mpr (isUnit_iff_ne_zero.mpr (left_ne_zero_of_mul hd)))

#print axioms generic_from_limit

/-- Sufficient real-variable expansion for a single column. The coordinate
s is the hardware perturbation and t the small wedge scale. The derivative
of the cubic remainder is allowed to vary continuously at t = 0. -/
structure ColumnExpansion (response : ℝ → ℝ → ℝ) (c : ℝ) where
  offset : ℝ → ℝ
  rest : ℝ → ℝ → ℝ
  slope : ℝ → ℝ
  expansion : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ᶠ s in 𝓝 (0 : ℝ),
      response t s = offset t + t^2 * (c*s + t * rest t s)
  differentiable : ∀ᶠ t in 𝓝[>] (0 : ℝ), HasDerivAt (rest t) (slope t) 0
  regular : ContinuousAt slope 0

theorem normalized_limit {response : ℝ → ℝ → ℝ} {c : ℝ}
    (h : ColumnExpansion response c) :
    Tendsto (fun t => deriv (response t) 0 / t^2) (𝓝[>] (0 : ℝ)) (𝓝 c) := by
  have lim : Tendsto (fun t => c + t*h.slope t) (𝓝[>] (0 : ℝ)) (𝓝 c) := by
    have h0 : ContinuousAt (fun t => c + t*h.slope t) 0 :=
      continuousAt_const.add (continuousAt_id.mul h.regular)
    simpa using h0.continuousWithinAt (s := Set.Ioi (0 : ℝ)) |>.tendsto
  apply lim.congr'
  filter_upwards [h.expansion, h.differentiable, self_mem_nhdsWithin] with t he hd ht
  have nn : t ≠ 0 := ne_of_gt ht
  have step : HasDerivAt (response t) (t^2 * (c + t*h.slope t)) 0 := by
    have lhs := ((hasDerivAt_id' (0 : ℝ)).const_mul c).add (hd.const_mul t)
    have total := (lhs.const_mul (t^2)).const_add (h.offset t)
    simp only [mul_one] at total
    exact total.congr_of_eventuallyEq he
  rw [step.deriv, mul_div_cancel_left₀ _ (pow_ne_zero _ nn)]

/-- If the measured coordinate families have the scaled chart expansions,
their column derivatives realize the limits needed for the rank argument. -/
theorem rank_from_expansions (op : IsOpen U) (conn : IsPreconnected U)
    (cert : Function.Injective (target n).mulVec)
    (M : E → Sq) (entries : ∀ i j, AnalyticOnNhd ℝ (fun z => M z i j) U)
    (path : ℝ → E) (change : ℝ → Sq)
    (valid : ∀ᶠ t in 𝓝[>] (0 : ℝ), path t ∈ U)
    (samples : Fin n → Fin n → ℝ → ℝ → ℝ)
    (expan : ∀ i j, ColumnExpansion (samples i j) (target n i j))
    (chart : ∀ i j, ∀ᶠ t in 𝓝[>] (0 : ℝ),
      (M (path t) * change t) i j = deriv (samples i j t) 0 / t^2) :
    let G := {z ∈ U | Function.Injective (M z).mulVec}
    IsOpen G ∧ U ⊆ closure G := by
  exact generic_from_limit op conn cert M entries path change valid
    (fun i j => (normalized_limit (expan i j)).congr' ((chart i j).mono (fun _ h => h.symm)))

#print axioms normalized_limit
#print axioms rank_from_expansions


/-- A rational readout checked on an open patch controls singular competitors
in the same connected analytic chart as well. No regularity of the second
preimage is used. The functions are the pulled-back numerator and denominator. -/
theorem continue_readout {Y : Type} (record : E → Y) (quantity : E → ℝ)
    (P Q : Y → ℝ) (conn : IsPreconnected U)
    (num : AnalyticOnNhd ℝ (P ∘ record) U)
    (den : AnalyticOnNhd ℝ (Q ∘ record) U) (out : AnalyticOnNhd ℝ quantity U)
    {z : E} (hz : z ∈ U)
    (patch : ∀ᶠ x in 𝓝 z, P (record x) = Q (record x) * quantity x)
    {a b : E} (ha : a ∈ U) (hb : b ∈ U)
    (same : record a = record b) (nz : Q (record a) ≠ 0) :
    quantity a = quantity b := by
  have eq := num.eqOn_of_preconnected_of_eventuallyEq (den.mul out) conn hz patch
  have eqA : P (record a) = Q (record a) * quantity a := eq ha
  have eqB : P (record b) = Q (record b) * quantity b := eq hb
  rw [← same] at eqB
  exact mul_left_cancel₀ nz (eqA.symm.trans eqB)

#print axioms continue_readout
end Analytic
end Wedge.Persistence
