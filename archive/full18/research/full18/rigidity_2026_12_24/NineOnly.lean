import NineConnected
import NineExtension
import SpecNine
import GraphPrior

/-! The algebraic certificate on the seventeen-tick generic graph
extends to the full connected nine-tick chart. No competitor or
generator has to transmit at the remaining eight times. Adapted
from SpecNine, SpecNative, WitnessTheorem and GraphPrior. -/
noncomputable section
namespace Wedge.Nine
open Wedge.Witness Wedge.AnalyticOptics MvPolynomial
open Wedge.Specialization Filter Topology
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500

def keep : Slot → Slot
  | .turn i b => .turn i b
  | .linear i => .linear i
  | .spot _ => Graph.first 0

def hardware (x : Params) (i : Slot) := physicalGraph x (keep i)
theorem boundaryNine {x : Params} (hx : x ∈ domainNine) (one : indicesAtLeastOne x) :
    x ∈ closure openNine := by
  let push : ℝ → Params := fun t j => x j + t
  have c : Continuous push := continuous_pi fun _ => continuous_const.add continuous_id
  have eq : push 0 = x := by funext j; exact add_zero _
  have lim : Tendsto push (𝓝[>] 0) (𝓝 x) := by
    have t : Tendsto push (𝓝[>] 0) (𝓝 (push 0)) := c.continuousWithinAt
    rw [eq] at t
    exact t
  have hold : ∀ᶠ t in 𝓝[>] (0 : ℝ), push t ∈ openNine := by
    filter_upwards [lim.eventually ((Record.chart20 9).1.eventually_mem hx),
      self_mem_nhdsWithin] with t h hpos
    refine ⟨h,fun i => ?_⟩
    exact lt_of_le_of_lt (one i) (lt_add_of_pos_right _ (show 0 < t from hpos))
  exact mem_closure_of_tendsto lim hold


open Wedge.NativeRank
theorem coordinates (hx : x ∈ domainNine) :
    AnalyticAt ℝ nine x := by
  apply AnalyticAt.pi (f := fun (i : Fin 18) y => output (Fin.castLE (by decide : 18 ≤ 34) i) y)
  intro j
  let i := Fin.castLE (by decide : 18 ≤ 34) j
  have h := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.chart (WitnessClock.tick (i.val/2))
  have strict : (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).Strict :=
    hx.strict ⟨i.val/2,by dsimp [i]; omega⟩
  have an := Scanner.screenAnalytic h strict
  change AnalyticAt ℝ (fun y => output i y) x
  by_cases e : axis i.val = true
  · simp only [NativeRank.output,e,if_true]
    exact analyticAt_snd.comp an
  · simp only [NativeRank.output,if_neg e]
    exact analyticAt_fst.comp an


theorem readings (i : Fin 18) : AnalyticOnNhd ℝ (fun x => nineSpots x i) domainNine := by
  intro x hx
  have q := (analyticAt_pi_iff (f := fun j y => nine y j)
    (e:=x) (𝕜:=ℝ)).mp (coordinates hx) i
  exact (Complex.ofRealCLM.analyticAt (nine x i)).comp (f:=fun y => nine y i) q

theorem hardware_analytic (i : Slot) :
    AnalyticOnNhd ℝ (fun x => hardware x i) domainNine := by
  intro x hx
  have coords := (analyticAt_pi_iff (f := fun (j : Fin 18) (x : Record.Parameters) => x j)
    (e:=x) (𝕜:=ℝ)).mp analyticAt_id
  have cast {f : Record.Parameters → ℝ} (d : AnalyticAt ℝ f x) :
      AnalyticAt ℝ (fun y => (f y : ℂ)) x :=
    (Complex.ofRealCLM.analyticAt (f x)).comp (f:=f) d
  cases i with
  | linear j => exact cast (coords (linearIndex j))
  | spot j => exact readings 0 x hx
  | turn j b =>
    have d : AnalyticAt ℝ (turnAngle j) x := analyticAt_const.mul (coords (turnIndex j))
    cases b
    · exact cast (Real.analyticAt_cos.comp (f:=turnAngle j) d)
    · exact cast (Real.analyticAt_sin.comp (f:=turnAngle j) d)

theorem finite_nine_only :
    ∃ V : Set Params, IsOpen V ∧ openNine ⊆ closure V ∧ V ⊆ openNine ∧
      ∀ a ∈ V, ∀ i : Slot, Set.Finite ((fun x => hardware x i) ''
        {b ∈ domainNine | indicesAtLeastOne b ∧
          Record.trace (Record.clock20 9) a = Record.trace (Record.clock20 9) b}) := by
  classical
  obtain ⟨K,kf,ka,ψ,hψ⟩ := generic_field
  have hg := graph_support hψ
  have hy (j : Fin 18) : AnalyticOnNhd ℝ (fun x => nineSpots x j) domainNine :=
    readings j
  have sub : openNine ⊆ domainNine := fun _ h => h.1
  have alg (i : Slot) : IsAlgebraic (observed ψ nineSpots)
      (ψ (restrict allowed (fun x => hardware x i))) :=
    Graph.overNine hg (keep i)
  choose d nz fin using fun i => finite_extended hψ allowed_open (by obtain ⟨t,h⟩ := center_inside.exists; exact ⟨center t,h⟩) subsetNine preconnected sub hy (hardware_analytic i) (alg i)
  let D := ∏ i, d i
  have Dnz : aeval (image ψ nineSpots) D ≠ 0 := by
    unfold D
    rw [map_prod]
    exact Finset.prod_ne_zero_iff.mpr (fun j _ => nz j)
  have somePoint : ∃ x ∈ allowed, atRecord nineSpots D x ≠ 0 := by
    by_contra bad
    apply Dnz
    rw [← image_eval]
    have z : restrict allowed (atRecord nineSpots D) = 0 := by
      funext x
      exact Classical.byContradiction fun h => bad ⟨x.val,x.property,h⟩
    rw [z,map_zero]
  obtain ⟨op,dense⟩ := generic_nonzero openNine_open preconnected
    (analytic_eval (fun j x h => hy j x (sub h)) D) (by obtain ⟨x,h,z⟩ := somePoint; exact ⟨x,subsetNine h,z⟩)
  refine ⟨_,op,dense,fun _ h => h.1,?_⟩
  intro a ha i
  have nza : atRecord nineSpots (d i) a ≠ 0 := by
    have u : eval (nineSpots a) D ≠ 0 := ha.2
    rw [show D = ∏ i, d i from rfl,map_prod] at u
    exact Finset.prod_ne_zero_iff.mp u i (Finset.mem_univ _)
  apply (fin i a nza).subset
  apply Set.image_mono
  rintro b ⟨hb,one,same⟩
  exact ⟨hb,boundaryNine hb one,nine_agree same⟩


#print axioms boundaryNine
#print axioms readings
#print axioms hardware_analytic
#print axioms finite_nine_only
end Wedge.Nine
