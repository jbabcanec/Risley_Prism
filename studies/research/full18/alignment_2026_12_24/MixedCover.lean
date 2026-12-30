import MixedParameter
import MixedBlock

/-! The first exit radical remains irrational after adjoining both
middle phases. Their signed rates determine a single rational cover. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open Wedge.RotorRadical Wedge.RotorAlignment Wedge.EulerExponents
variable [CharZero L] [IsAlgClosed L] {δ : Diff L} {I : L} {X Y : Tick L}

theorem first_cover (hI : I*I = -1) {a : Stage L}
    (q : Fixed (frozen δ) a) (norm : δ.D (dot a.u a.u) = 0) (ga : StageGeneric a)
    (moving : δ.D (phase I a.u) ≠ 0)
    {x y r s : L} (dx : δ.D x = x) (rr : RationalExponent r) (rs : RationalExponent s)
    (da : δ.D (phase I a.u) = r*phase I a.u) (dy : δ.D y = s*y) :
    ∃ φ : RatFunc (constantsOf δ) →+* L, emb φ = (constantsOf δ).subtype ∧
      Nonempty (Turn φ a) ∧ (rotorBase φ).mem x ∧ (rotorBase φ).mem (phase I a.u) ∧
      (rotorBase φ).mem y := by
  let : IsAlgClosed (constantsOf δ) := constant_closed δ
  have nr : r ≠ 0 := fun h => moving (by rw [da,h,zero_mul])
  obtain ⟨m,n,k,hm,hn,hk⟩ := common_orders nr rr rs
  obtain ⟨t,nt,ht⟩ := radius (u:=a.u) (mem_fixed δ norm) ga.u2
  have tn : (t:L) ≠ 0 := (map_ne_zero (constantsOf δ).subtype).mpr nt
  obtain ⟨z,hz⟩ := IsAlgClosed.exists_pow_nat_eq (phase I a.u / (t:L)) hm
  have e : phase I a.u = (t:L)*z^m := by rw [hz,mul_div_cancel₀ _ tn]
  have nz : z ≠ 0 := fun h => phase_ne hI ga.u2 (by rw [e,h,zero_pow hm.ne',mul_zero])
  have nc : ¬ (frozen δ).mem z := by
    rintro ⟨c,rfl⟩
    apply moving
    rw [e]
    have zz : δ.D ((constantsOf δ).subtype (t*c^m)) = 0 := (t*c^m).property
    rw [map_mul,map_pow] at zz
    exact zz
  obtain ⟨φ,hφ,p⟩ := make_parameter _ z nc
  obtain ⟨i,hi⟩ := i_fixed δ hI
  have im : i*i = -1 := by
    apply (constantsOf δ).subtype.injective
    rw [map_mul,map_neg,map_one,hi,hI]
  have f : Fixed (frozenBase φ) a := by rw [frozen_eq,hφ]; exact q
  have u : a.u = scale (emb φ t) ((system φ i im).f m) := by
    rw [system_coord im hφ p,hφ,zpow_natCast,hi]
    exact coord_face hI (pow_ne_zero m nz) tn ht e
  let T : Turn φ a := ⟨i,im,m,hm,t,nt,u,f⟩
  rw [e] at da
  obtain ⟨v,dv,hv⟩ := parameter_rate nz tn (show δ.D (t:L) = 0 from t.property) da
  have mn : (m:L) ≠ 0 := by exact_mod_cast hm.ne'
  have nx : (n:L)*v = 1 := by
    apply mul_left_cancel₀ mn
    rw [mul_left_comm, hv, hn,mul_one]
  have ky : (k:L)*v = s := by
    apply mul_left_cancel₀ mn
    rw [mul_left_comm,hv,hk,mul_comm]
  refine ⟨φ,hφ,⟨T⟩,rate_member hφ p nz dv (k:=n) (by rw [nx,one_mul,dx]),?_,
    rate_member hφ p nz dv (k:=k) (by rw [ky,dy])⟩
  refine ⟨RatFunc.C t * RatFunc.X^m,?_⟩
  rw [map_mul,map_pow,p, e]
  change emb φ t * z^m = _
  rw [hφ]
  rfl

theorem lower_cover (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 1) (moving : δ.D (phase I Y.a.u) ≠ 0) :
    ∃ φ : RatFunc (constantsOf δ) →+* L, emb φ = (constantsOf δ).subtype ∧
      Nonempty (Turn φ Y.a) ∧ ∀ x ∈ lowerSet I X Y, (rotorBase φ).mem x := by
  obtain ⟨r,rr,da⟩ := act.velocity hI rx.gb 0 ry.ga
  obtain ⟨s,rs,db⟩ := act.velocity hI rx.gb 1 ry.gb
  have dx : δ.D (phase I X.b.u) = phase I X.b.u :=
    (act.source 1).trans (if_pos rfl)
  obtain ⟨φ,e,t,u,v,w⟩ := first_cover hI act.second.initial (act.second.norm 0) ry.ga
    moving dx rr rs da db
  refine ⟨φ,e,t,?_⟩
  intro x hx
  rcases (show x = phase I X.b.u ∨ x = phase I Y.a.u ∨ x = phase I Y.b.u from
    by simpa only [lowerSet,Set.mem_insert_iff,Set.mem_singleton_iff] using hx) with rfl | rfl | rfl
  · exact u
  · exact v
  · exact w

theorem first_exit (hI : I*I = -1) (rx : PhysicalTick X) (ry : PhysicalTick Y)
    (act : Block δ I X Y 1) (moving : δ.D (phase I Y.a.u) ≠ 0) :
    ¬ (span δ (lowerSet I X Y)).mem (exit Y.a) := by
  let : IsAlgClosed (constantsOf δ) := constant_closed δ
  obtain ⟨φ,e,⟨t⟩,sub⟩ := lower_cover hI rx ry act moving
  exact fun h => (t.irrational ry.fa ry.ga.q2).1 (span_parameter e sub h)

#print axioms lower_cover
#print axioms first_exit
#print axioms first_cover
end Wedge.Mixed
