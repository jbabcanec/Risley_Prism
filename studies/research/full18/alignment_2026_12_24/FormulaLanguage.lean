import TimesTameTable

/-! A language of bounded restrictions of real analytic functions,
together with total real division and square root. The analytic
generators are defined on the entire Euclidean input space. -/
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Tame Wedge.Tenth
open Wedge.Terminal Wedge.Publication
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

inductive Expr : (Trials → ℝ) → Prop
| analytic {f} : AnalyticOnNhd ℝ f univ → Expr f
| const (a : ℝ) : Expr (fun _ => a)
| add {f g} : Expr f → Expr g → Expr (fun z => f z + g z)
| sub {f g} : Expr f → Expr g → Expr (fun z => f z - g z)
| mul {f g} : Expr f → Expr g → Expr (fun z => f z * g z)
| div {f g} : Expr f → Expr g → Expr (fun z => f z / g z)
| sqrt {f} : Expr f → Expr (fun z => Real.sqrt (f z))
| abs {f} : Expr f → Expr (fun z => |f z|)

inductive Test : Set Trials → Prop
| lt {f g} : Expr f → Expr g → Test {z | f z < g z}
| le {f g} : Expr f → Expr g → Test {z | f z ≤ g z}
| eq {f g} : Expr f → Expr g → Test {z | f z = g z}
| and {P Q : Trials → Prop} : Test {z | P z} → Test {z | Q z} → Test {z | P z ∧ Q z}
| neg {P : Trials → Prop} : Test {z | P z} → Test {z | ¬ P z}
| all {ι : Type} [Fintype ι] {P : Trials → ι → Prop} :
    (∀ i, Test {z | P z i}) → Test {z | ∀ i, P z i}

def Pair (p : Trials → Plane) := Expr (fun z => (p z).1) ∧ Expr (fun z => (p z).2)
def Coords (x : Trials → Parameters) := ∀ i, Expr (fun z => x z i)

#print axioms Expr
#print axioms Test
#print axioms Pair
#print axioms Coords
end Wedge.Formula
