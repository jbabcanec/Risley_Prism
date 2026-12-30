import FormulaReduction

/-! A coordinate of a rival scanner is attached as an auxiliary time
coordinate to the bounded first-nine coincidence set. The final test
does not require any additional optical measurement. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization

def rivalCoordinate (B : ℝ) (τ : Times) (x : Parameters) (i : Fin 18) : Set Trials :=
  {z | z.1 = x ∧ z.2.1 ∈ box B ∧ z.2.1 ∈ domain τ ∧
       trace τ z.2.1 = trace τ z.1 ∧ z.2.2 = z.2.1 i}

theorem coordinate_test (B : ℝ) (τ : Times) (x : Parameters) (i : Fin 18) :
    Test (rivalCoordinate B τ x i) := by
  have hx : Test {z : Trials | ∀ j, z.1 j = x j} :=
    Test.all fun j => Test.eq (first_inputs.coords j) (Expr.const (x j))
  have a : Test {z : Trials | z.1 = x} := hx.replace_test (fun _ => funext_iff)
  exact a.and ((table_test second_inputs.coords B).and ((domain_test second_inputs τ).and
    ((same_record second_inputs first_inputs τ).and
      (Test.eq (Expr.analytic trial_time) (second_inputs.coords i)))))

theorem coordinate_bound (B : ℝ) (τ : Times) (x : Parameters) (i : Fin 18) :
    Bornology.IsBounded (rivalCoordinate B τ x i) := by
  have first := isCompact_singleton (x := x)
  have a := (box_bounded B).isCompact_closure
  have c : IsCompact ((fun z : Parameters => z i) '' closure (box B)) :=
    a.image (continuous_apply i)
  apply (first.isBounded.prod ((box_bounded B).prod c.isBounded)).subset
  rintro z ⟨h,m,_,_,e⟩
  exact ⟨h,m,z.2.1,subset_closure m,e.symm⟩

#print axioms coordinate_test
#print axioms coordinate_bound
end Wedge.Local
