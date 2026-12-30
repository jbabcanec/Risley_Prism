import GermQuadratic
open Filter Topology
noncomputable section

namespace Wedge.GermJet.Variation
open Wedge.GermJet Wedge.Jet

/-- Equality in the truncated ring preserves the actual first jet
on the vertical line. In particular the inverse formulas need only
the same ring equalities as normalized_triple. -/
theorem vertical_dropped {f : A} (h : πj f = 0) :
    ev 0 f = 0 ∧ vertical f 0 = 0 := by
  obtain ⟨g,b,eq⟩ := Ideal.Quotient.eq_zero_iff_mem.mp h
  have z : ev 0 f=0 := by
    change f.val (0,0) = 0
    have e := eq.self_of_nhds
    change f.val (0,0)= (0:ℝ)^3 * g.val (0,0) + (0:ℝ)^2 * b.val (0,0) at e
    simpa using e
  have path : ContinuousAt (fun s : ℝ => ((0:ℝ),s)) 0 :=
    continuousAt_const.prodMk_nhds continuousAt_id
  have id := hasDerivAt_id' (0:ℝ)
  have sq : HasDerivAt (fun s : ℝ => s^2) 0 0 := by
    simpa only [pow_two,Pi.mul_def,zero_mul,mul_zero,add_zero] using id.mul id
  have prod := sq.mul (vertical_spec b).self_of_nhds
  simp only [pow_two,zero_mul,add_zero] at prod
  refine ⟨z,(vertical_spec f).self_of_nhds.unique (prod.congr_of_eventuallyEq ?_)⟩
  filter_upwards [path.eventually eq] with s hs
  change f.val (0,s) = (0:ℝ)^3 * g.val (0,s) + s^2 * b.val (0,s) at hs
  simpa [pow_two] using hs

theorem vertical_same {a b : A} (h : πj a = πj b) :
    ev 0 a = ev 0 b ∧ vertical a 0 = vertical b 0 := by
  have eq : πj (a-b)=0 := by rw [map_sub,h,sub_self]
  have p := vertical_dropped eq
  rw [map_sub,dSub,sub_eq_zero,sub_eq_zero] at p
  exact p

theorem jetInverse {a b : A} (h : πj a * πj b = 1) :
    ev 0 a * ev 0 b = 1 ∧ vertical b 0 = -(vertical a 0 * ev 0 b) * ev 0 b := by
  rw [← map_mul,← map_one πj] at h
  have one : vertical 1 0=0 := dConst (c:=1) (Eventually.of_forall (fun _ => rfl))
  obtain ⟨e,d⟩ := vertical_same h
  rw [map_mul,map_one] at e
  rw [dMul,one] at d
  exact ⟨e,by grind only⟩

theorem jetSelfRate {L I k i : A} (lk : πj L * πj k = 1) (ii : πj I * πj i = 1) :
    vertical (k*i*i) 0 =
      (-vertical L 0 * ev 0 k - 2 * vertical I 0 * ev 0 i) * ev 0 (k*i*i) := by
  simp only [dMul,(jetInverse lk).2,(jetInverse ii).2,map_mul]
  ring

theorem jetCrossRate {I R J i r j : A}
    (ii : πj I * πj i = 1) (rr : πj R * πj r = 1) (jj : πj J * πj j = 1) :
    vertical (i*r*j) 0 =
      (-vertical I 0 * ev 0 i - vertical R 0 * ev 0 r - vertical J 0 * ev 0 j) * ev 0 (i*r*j) := by
  simp only [dMul,(jetInverse ii).2,(jetInverse rr).2,(jetInverse jj).2,map_mul]
  ring

#print axioms vertical_same
#print axioms jetInverse
#print axioms jetSelfRate
#print axioms jetCrossRate
end Wedge.GermJet.Variation
