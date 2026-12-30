import FormulaLanguage
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Tame Wedge.Tenth
open Wedge.Terminal Wedge.Publication
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

def Entire (f : Trials → ℝ) := AnalyticOnNhd ℝ f univ
def Inputs (x : Trials → Parameters) := ∀ i, Entire (fun z => x z i)
variable {x : Trials → Parameters} {t : Trials → ℝ}

theorem Inputs.coords (c : Inputs x) : Coords x := fun j => Expr.analytic (c j)

theorem first_inputs : Inputs (fun z => z.1) := by
  intro i z _
  have c : AnalyticAt ℝ (fun x : Parameters => x i) z.1 :=
    (analyticAt_pi_iff (f:=fun j (x : Parameters) => x j) (e:=z.1)).mp analyticAt_id i
  exact c.comp (f:=fun u : Trials => u.1) analyticAt_fst

theorem second_inputs : Inputs (fun z => z.2.1) := by
  intro i z _
  have c : AnalyticAt ℝ (fun x : Parameters => x i) z.2.1 :=
    (analyticAt_pi_iff (f:=fun j (x : Parameters) => x j) (e:=z.2.1)).mp analyticAt_id i
  exact c.comp (f:=fun u : Trials => u.2.1) (analyticAt_fst.comp analyticAt_snd)

theorem trial_time : Entire (fun z => z.2.2) :=
  fun _ _ => analyticAt_snd.comp analyticAt_snd

theorem tangent {f : Trials → ℝ} (e : Entire f) : Expr (fun z => Real.tan (f z)) := by
  simp only [Real.tan_eq_sin_div_cos]
  exact (Expr.analytic (f:=fun z => Real.sin (f z)) (fun z h =>
    Real.analyticAt_sin.comp (e z h))).div (Expr.analytic (f:=fun z => Real.cos (f z))
    (fun z h => Real.analyticAt_cos.comp (e z h)))

theorem face_input (c : Inputs x) (a : Entire t) (i : Fin 3) :
    Pair (fun z => face ((unpack (x z)).rotor i) (t z)) := by
  let w (z : Trials) := angle ((unpack (x z)).rotor i) (t z)
  have aw : Entire w := by
    intro z h
    have v : AnalyticAt ℝ (fun z => ((unpack (x z)).rotor i).speed) z :=
      c (Fin.castLE (by decide : 3 ≤ 18) i) z h
    have p : AnalyticAt ℝ (fun z => ((unpack (x z)).rotor i).phase) z :=
      c (Fin.castLE (by decide : 3 ≤ 18) i + 6) z h
    exact ((analyticAt_const.mul v).mul (a z h)).add p
  have s := tangent (c (Fin.castLE (by decide : 3 ≤ 18) i + 3))
  exact ⟨s.mul (Expr.analytic (f:=fun z => Real.cos (w z))
    (fun z h => Real.analyticAt_cos.comp (aw z h))),
    s.mul (Expr.analytic (f:=fun z => Real.sin (w z))
    (fun z h => Real.analyticAt_sin.comp (aw z h)))⟩

theorem Test.replace_test {s r : Set Trials} (h : Test s) (e : ∀ z, z ∈ r ↔ z ∈ s) : Test r :=
  (Set.ext e).symm ▸ h

theorem pair_equal {f g : Trials → Plane} (a : Pair f) (b : Pair g) :
    Test {z | f z = g z} :=
  ((Test.eq a.1 b.1).and (Test.eq a.2 b.2)).replace_test fun _ => Prod.ext_iff

theorem inputs_differ {y : Trials → Parameters} (a : Inputs x) (b : Inputs y) :
    Test {z | x z ≠ y z} := by
  have w : Test {z | ∀ i, x z i = y z i} := Test.all (fun i => Test.eq (a.coords i) (b.coords i))
  exact w.neg.replace_test (fun _ => not_congr funext_iff)

#print axioms first_inputs
#print axioms second_inputs
#print axioms trial_time
#print axioms face_input
#print axioms pair_equal
#print axioms inputs_differ
end Wedge.Formula
