import SpecLink
import SpecFinite
import GraphFinite

/-!
Generic finiteness from nine positions, among competitors admitted for
all 17 exposures. The remaining eight positions need not be matched.
In particular the competitor can have singular Jacobian or index one.
-/
noncomputable section
namespace Wedge.Specialization
open Wedge.Witness Wedge.AnalyticOptics MvPolynomial

deriving instance Fintype for Wedge.Witness.Slot

set_option maxHeartbeats 1600000

theorem analytic_domain (i : Slot) :
    AnalyticOnNhd ℝ (fun x => physicalGraph x i) domain17 := by
  intro x hx
  have coords := (analyticAt_pi_iff (f := fun (j : Fin 18) (x : Record.Parameters) => x j)
    (e:=x) (𝕜:=ℝ)).mp analyticAt_id
  have cast {f : Record.Parameters → ℝ} (d : AnalyticAt ℝ f x) :
      AnalyticAt ℝ (fun y => (f y : ℂ)) x :=
    (Complex.ofRealCLM.analyticAt (f x)).comp (f:=f) d
  cases i with
  | linear j => exact cast (coords (linearIndex j))
  | spot j => exact output_analytic j x hx
  | turn j b =>
    have d : AnalyticAt ℝ (turnAngle j) x := analyticAt_const.mul (coords (turnIndex j))
    cases b
    · exact cast (Real.analyticAt_cos.comp (f:=turnAngle j) d)
    · exact cast (Real.analyticAt_sin.comp (f:=turnAngle j) d)

def nineSpots (x : Params) (i : Fin 18) := physicalGraph x (Graph.first i)

theorem nine_agree {a b : Params}
    (e : Record.trace (Record.clock20 9) a = Record.trace (Record.clock20 9) b) :
    nineSpots a = nineSpots b := by
  funext j
  exact congrArg Complex.ofReal (congrFun (NativeRank.nine_trace e) j)

theorem finite_nine :
    ∃ V : Set Params, IsOpen V ∧ allowed ⊆ closure V ∧ V ⊆ allowed ∧
      ∀ a ∈ V, ∀ i : Slot, Set.Finite ((fun x => physicalGraph x i) ''
        {b ∈ domain17 | indicesAtLeastOne b ∧
          Record.trace (Record.clock20 9) a = Record.trace (Record.clock20 9) b}) := by
  classical
  obtain ⟨K,kf,ka,ψ,hψ⟩ := generic_field
  have hg := graph_support hψ
  have hy (j : Fin 18) : AnalyticOnNhd ℝ (fun x => nineSpots x j) domain17 :=
    analytic_domain (Graph.first j)
  have sub : allowed ⊆ domain17 := fun _ h => h.1
  have alg (i : Slot) : IsAlgebraic (observed ψ nineSpots)
      (ψ (restrict allowed (fun x => physicalGraph x i))) :=
    Graph.overNine hg i
  choose d nz fin using fun i => finite_values hψ sub hy (analytic_domain i) (alg i)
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
  obtain ⟨op,dense⟩ := generic_nonzero allowed_open allowed_connected
    (analytic_eval (fun j x h => hy j x (sub h)) D) somePoint
  refine ⟨_,op,dense,fun _ h => h.1,?_⟩
  intro a ha i
  have nza : atRecord nineSpots (d i) a ≠ 0 := by
    have u : eval (nineSpots a) D ≠ 0 := ha.2
    rw [show D = ∏ i, d i from rfl,map_prod] at u
    exact Finset.prod_ne_zero_iff.mp u i (Finset.mem_univ _)
  apply (fin i a nza).subset
  apply Set.image_mono
  rintro b ⟨hb,one,same⟩
  exact ⟨hb,boundary hb one,nine_agree same⟩

#print axioms analytic_domain
#print axioms nine_agree
#print axioms finite_nine
end Wedge.Specialization
end
