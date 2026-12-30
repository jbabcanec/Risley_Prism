import FormulaOptics
import FormulaTable
import TenOptimal

/-! The whole bounded coincidence set is described by tests on globally
analytic functions, real arithmetic, absolute values and square roots.
The only extra hypothesis for the finite-exception strengthening is a
general parametrization theorem in bounded real analytic geometry. -/
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Tame Wedge.Tenth
open Wedge.Terminal Wedge.Publication
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

variable {τ : Fin 9 → ℝ}

theorem domain_test {x : Trials → Parameters} (a : Inputs x) (τ : Fin 9 → ℝ) :
    Test {z | x z ∈ domain τ} := by
  have p (i : Fin 9) : Entire (fun _ => τ i) := fun _ _ => analyticAt_const
  have d : Test {z | ∀ i, (snapshot (unpack (x z)) (τ i)).Strict} :=
    Test.all (fun i => (optics a (p i)).1)
  exact ((chart_test a.coords).and d).replace_test fun _ =>
    ⟨fun h => ⟨h.chart,h.strict⟩,fun h => ⟨h.1,h.2⟩⟩

theorem incidence_test (B a b : ℝ) (τ : Fin 9 → ℝ) :
    Test (incidence (box B) τ (Icc a b)) := by
  have l := Expr.analytic trial_time
  have h := (Test.le (Expr.const a) l).and (Test.le l (Expr.const b))
  have x := first_inputs
  have y := second_inputs
  have p := optics x trial_time
  have q := optics y trial_time
  have r := (table_test x.coords B).and ((table_test y.coords B).and
    ((inputs_differ x y).and ((domain_test x τ).and ((domain_test y τ).and
      (same_record x y τ)))))
  have last := ((chart_test x.coords).and p.1).and (((chart_test y.coords).and q.1).and
    (pair_equal p.2 q.2))
  exact h.and (r.and last)

theorem incidence_bounded (B a b : ℝ) (τ : Fin 9 → ℝ) :
    Bornology.IsBounded (incidence (box B) τ (Icc a b)) :=
  ((box_bounded B).prod ((box_bounded B).prod isCompact_Icc.isBounded)).subset
    (fun _ h => ⟨h.2.1.1,h.2.1.2.1,h.1⟩)

def BoundedParametrization : Prop :=
  ∀ E : Set Trials, Bornology.IsBounded E → Test E → Parametrized E

theorem finite_exceptions (cells : BoundedParametrization)
    (B a b : ℝ) (d : Function.Injective τ) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ Icc a b ∧
      ∀ t ∈ Icc a b, t ∉ T → identifies B (tenth τ t) :=
  table_design (Fold.Physical.resolved_rank τ d)
    (cells _ (incidence_bounded B a b τ) (incidence_test B a b τ))

#print axioms domain_test
#print axioms incidence_test
#print axioms incidence_bounded
#print axioms finite_exceptions
end Wedge.Formula
