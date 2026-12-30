import FormulaInput
import FormulaStage
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Tame Wedge.Tenth
open Wedge.Terminal Wedge.Publication
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

theorem optics {x : Trials → Parameters} {t : Trials → ℝ} (c : Inputs x) (a : Entire t) :
    Test {z | (snapshot (unpack (x z)) (t z)).Strict} ∧
    Pair (fun z => posn (x z) (t z)) := by
  have s : Pair (fun z => slope (unpack (x z))) := ⟨tangent (c 14),tangent (c 15)⟩
  have len := ((Expr.const 1).add (pair_dot s s)).sqrt
  have off : Pair (fun z => (unpack (x z)).offset) := ⟨c.coords 16,c.coords 17⟩
  exact scanner_test (v:=fun z => snapshot (unpack (x z)) (t z))
    (pair_advance off (Expr.const 6) s) (pair_inside s len)
    (face_input c a 0) (face_input c a 1) (face_input c a 2)
    (c.coords 9) (c.coords 10) (c.coords 11) (c.coords 13) (c.coords 12)

theorem same_record {x y : Trials → Parameters} (c : Inputs x) (d : Inputs y)
    (τ : Fin 9 → ℝ) : Test {z | trace τ (x z) = trace τ (y z)} := by
  have p (i : Fin 9) : Entire (fun _ => τ i) := fun _ _ => analyticAt_const
  have q : Test {z | ∀ i, posn (x z) (τ i) = posn (y z) (τ i)} :=
    Test.all fun i => pair_equal (optics c (p i)).2 (optics d (p i)).2
  exact q.replace_test fun _ => funext_iff

#print axioms optics
#print axioms same_record
end Wedge.Formula
