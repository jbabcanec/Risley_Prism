import TenthReal

/-! Clock compatibility from ordinary rate, angle and index constraints.
The generic scanner can be restricted to active wedges and strict indices.
Every alternative includes flat and unit-index slots. -/
noncomputable section
open Set
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Sampling
open Wedge.GlobalReduction Wedge.Specialization Wedge.Candidates
open Wedge.Readout Wedge.Identification Wedge.Readout.RealClock
set_option maxHeartbeats 2100000

structure Bounds (P : Set Parameters) (s : ℝ) : Prop where
  speed : ∀ x ∈ P, ∀ i, |((unpack x).rotor i).speed| ≤ 7*s/40
  tilt : ∀ x ∈ P, ∀ i, nonnegative ((unpack x).rotor i).wedge
  phase : ∀ x ∈ P, ∀ i, full ((unpack x).rotor i).phase
  glass : ∀ x ∈ P, indicesAtLeastOne x

def exceptionalPlanes : Set Parameters :=
  (⋃ i : Fin 3, {x : Parameters | ((unpack x).rotor i).wedge = 0}) ∪
  (⋃ i : Fin 3, {x : Parameters | ((unpack x).rotor i).glass = 1})

theorem thinPlanes : IsMeagre exceptionalPlanes :=
  (isMeagre_iUnion (fun i : Fin 3 => thinPlane (Fin.castLE (by decide : 3 ≤ 18) i + 3) 0)).union
    (isMeagre_iUnion (fun i : Fin 3 => thinPlane (Fin.castLE (by decide : 3 ≤ 18) i + 9) 1))

theorem deriveClock {P : Set Parameters} {n : ℕ} (hn : 0 < (n : ℝ))
    (bounds : Bounds P n) : ClockPrior P n hn := by
  let z := rescale n hn
  have domainZ (x : Parameters) (dx : x ∈ domain (tick 0 n)) : z x ∈ domain17 := by
    apply (Sampling.domain_eq n x 17).mpr
    have eq : tick 0 n = Sampling.clock n 17 := by
      funext i
      simp only [tick,Rat.cast_zero,zero_add,Sampling.clock]
    rwa [eq] at dx
  have wedge (x : Parameters) (i : Fin 3) :
      ((unpack (z x)).rotor i).wedge = ((unpack x).rotor i).wedge := by
    have no : ¬ (Fin.castLE (by decide : 3 ≤ 18) i + 3).val < 3 := by revert i; decide
    change ((unpack (Sampling.scale (20 / (n:ℝ)) x)).rotor i).wedge = _
    simp only [unpack,Sampling.scale,if_neg no]
  have adm : ∀ x ∈ P, x ∈ domain (tick 0 n) →
      indicesAtLeastOne (z x) ∧ Admitted december (scanner.native (z x)) (scanner.beam (z x)) := by
    intro x hx dx
    have d := domainZ x dx
    have idx : indicesAtLeastOne (z x) := by
      intro i
      exact (index_eq n x i).symm ▸ bounds.glass x hx i
    refine ⟨idx,⟨?_,?_,?_,fun i => lt_of_lt_of_le zero_lt_one (idx i),
      strictBeam d,d.chart.ax,d.chart.ay,(Wedge.SensorLink.launch _).symm⟩⟩
    · intro i
      have p := abs_le.mp ((rate_bound hn _).mpr (bounds.speed x hx i))
      have lt : (Fin.castLE (by decide : 3 ≤ 18) i).val < 3 := i.isLt
      change speedOK ((unpack (Sampling.scale (20/(n:ℝ)) x)).rotor i).speed
      simpa only [speedOK,unpack,Sampling.scale,if_pos lt] using p
    · intro i
      exact (wedge x i).symm ▸ bounds.tilt x hx i
    · intro i
      have no : ¬ (Fin.castLE (by decide : 3 ≤ 18) i + 6).val < 3 := by revert i; decide
      change full ((unpack (Sampling.scale (20/(n:ℝ)) x)).rotor i).phase
      simpa only [unpack,Sampling.scale,if_neg no] using bounds.phase x hx i
  refine ⟨adm,exceptionalPlanes,thinPlanes,?_⟩
  intro x hx good dx
  obtain ⟨idx,v⟩ := adm x hx dx
  refine ⟨⟨domainZ x dx,?_⟩,⟨?_,v.ray,v.x,v.y,v.tangent⟩⟩
  · intro i
    apply lt_of_le_of_ne (idx i)
    intro e
    have gi : ((unpack (z x)).rotor i).glass = ((unpack x).rotor i).glass := index_eq n x i
    exact good (Or.inr (mem_iUnion.mpr ⟨i,gi.symm.trans e.symm⟩))
  · intro i
    refine ⟨v.speed i,v.wedge i,v.phase i,v.positive i,positiveFace _ ?_ (v.wedge i)⟩
    rw [show (scanner.native (z x)).rotor i = (unpack (z x)).rotor i from rfl,wedge]
    apply lt_of_le_of_ne (bounds.tilt x hx i).1
    intro e
    exact good (Or.inl (mem_iUnion.mpr ⟨i,e.symm⟩))

#print axioms thinPlanes
#print axioms deriveClock
end Wedge.Tenth
