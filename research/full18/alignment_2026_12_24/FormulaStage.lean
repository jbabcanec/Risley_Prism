import FormulaLanguage

/-! Arithmetic expressions and sign tests for Snell propagation.
The closure argument applies to arbitrary input formulas. Each
stage includes its own strict transmission and flight conditions. -/
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.Terminal Wedge.Tenth
set_option maxHeartbeats 1700000
set_option maxRecDepth 5000

theorem pair_dot {p q : Trials → Plane} (hp : Pair p) (hq : Pair q) :
    Expr (fun z => dot (p z) (q z)) :=
  (hp.1.mul hq.1).add (hp.2.mul hq.2)

theorem pair_inside {q : Trials → Plane} {a : Trials → ℝ} (hq : Pair q) (ha : Expr a) :
    Pair (fun z => inside (q z) (a z)) :=
  ⟨hq.1.div ha,hq.2.div ha⟩

theorem pair_advance {p q : Trials → Plane} {a : Trials → ℝ}
    (hp : Pair p) (ha : Expr a) (hq : Pair q) :
    Pair (fun z => advance (p z) (a z) (q z)) :=
  ⟨hp.1.add (ha.mul hq.1),hp.2.add (ha.mul hq.2)⟩

theorem stage_test {a : Trials → StageInput}
    (p : Pair (fun z => (a z).p)) (q : Pair (fun z => (a z).q))
    (u : Pair (fun z => (a z).u)) (n : Expr (fun z => (a z).n))
    (ell : Expr (fun z => (a z).ell)) :
    Test {z | (a z).Strict} ∧ Pair (fun z => (a z).y) ∧ Pair (fun z => (a z).Q) := by
  have zero := Expr.const 0
  have one := Expr.const 1
  have three := Expr.const 3
  have air : Expr (fun x => (a x).air) := one.sub (pair_dot q q)
  have glass : Expr (fun x => (a x).glass) := (n.mul n).sub (pair_dot q q)
  have H : Expr (fun x => (a x).H) := glass.sqrt
  have D : Expr (fun x => (a x).D) := one.add (pair_dot u u)
  have P : Expr (fun x => (a x).P) := H.sub (pair_dot u q)
  have discr : Expr (fun x => (a x).discr) :=
    (P.mul P).sub (D.mul ((n.mul n).sub one))
  have Z : Expr (fun x => (a x).Z) := H.sub ((P.sub discr.sqrt).div D)
  have Q : Pair (fun x => (a x).Q) := pair_advance q (H.sub Z) u
  have r : Pair (fun x => (a x).r) := pair_inside q H
  have den : Expr (fun x => (a x).den) := one.sub (pair_dot u r)
  have height : Expr (fun x => (a x).t) :=
    (pair_dot u (pair_advance p three r)).div den
  have inner : Expr (fun x => (a x).innerLength) := three.add height
  have outer : Expr (fun x => (a x).outerLength) := ell.sub height
  have exit : Pair (fun x => (a x).exitPoint) := pair_advance p inner r
  have y : Pair (fun x => (a x).y) := pair_advance exit outer (pair_inside Q Z)
  refine ⟨?_,y,Q⟩
  have eq : {z | (a z).Strict} = {z |
      0 < (a z).n ∧ 0 < (a z).ell ∧ 0 < (a z).air ∧ 0 < (a z).glass ∧
      0 < (a z).P ∧ 0 < (a z).discr ∧ 0 < (a z).Z ∧
      0 < (a z).innerLength ∧ 0 < (a z).outerLength} := by
    ext z
    constructor
    · intro h
      exact ⟨h.index,h.spacing,h.incident,h.inside,h.entry,h.transmitted,h.forward,
        h.interior,h.exterior⟩
    · rintro ⟨a,b,c,d,e,f,g,h,i⟩
      exact ⟨a,b,c,d,e,f,g,h,i⟩
  rw [eq]
  exact (Test.lt zero n).and ((Test.lt zero ell).and ((Test.lt zero air).and
    ((Test.lt zero glass).and ((Test.lt zero P).and ((Test.lt zero discr).and
      ((Test.lt zero Z).and ((Test.lt zero inner).and (Test.lt zero outer))))))))

theorem scanner_test {v : Trials → Scanner}
    (p : Pair (fun z => (v z).p)) (q : Pair (fun z => (v z).q))
    (u₁ : Pair (fun z => (v z).u₁)) (u₂ : Pair (fun z => (v z).u₂))
    (u₃ : Pair (fun z => (v z).u₃))
    (n₁ : Expr (fun z => (v z).n₁)) (n₂ : Expr (fun z => (v z).n₂))
    (n₃ : Expr (fun z => (v z).n₃)) (g : Expr (fun z => (v z).g))
    (d : Expr (fun z => (v z).d)) :
    Test {z | (v z).Strict} ∧ Pair (fun z => (v z).screen) := by
  obtain ⟨s₁,p₁,q₁⟩ := stage_test (a := fun z => (v z).one) p q u₁ n₁ g
  obtain ⟨s₂,p₂,q₂⟩ := stage_test (a := fun z => (v z).two) p₁ q₁ u₂ n₂ g
  obtain ⟨s₃,p₃,_⟩ := stage_test (a := fun z => (v z).three) p₂ q₂ u₃ n₃ d
  refine ⟨?_,p₃⟩
  have eq : {z | (v z).Strict} =
      {z | (v z).one.Strict ∧ (v z).two.Strict ∧ (v z).three.Strict} := by
    ext z
    constructor
    · intro h
      exact ⟨h.v₁,h.v₂,h.v₃⟩
    · rintro ⟨a,b,c⟩
      exact ⟨a,b,c⟩
  rw [eq]
  exact s₁.and (s₂.and s₃)

#print axioms pair_dot
#print axioms pair_inside
#print axioms pair_advance
#print axioms stage_test
#print axioms scanner_test
end Wedge.Formula
