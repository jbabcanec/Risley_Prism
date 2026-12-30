import EulerConstants
import StackParameter
import CoverDescent

/-! A differential criterion for the optical comparison. The speed
direction commutes with the phase direction and acts with the same
logarithmic derivative on the alternate clock. This freezes the phase
coefficient without assuming a constant rational matrix. -/
noncomputable section
namespace Wedge.Flow
open Wedge.Cover Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.RotorRadical Wedge.Ordered
open scoped IntermediateField
local notation "Diff" => Wedge.EulerExponents.Derivation
variable {L : Type} [Field L]
set_option maxHeartbeats 2400000
set_option maxRecDepth 6000

theorem frozenRate {δ η : Diff L} {v r : L}
    (nv : v ≠ 0) (cross : δ.D v = 0) (speed : η.D v = r*v)
    (bracket : δ.D (η.D v) = η.D (δ.D v)) : δ.D r = 0 := by
  rw [speed,cross,δ.mul,cross,η.zero,mul_zero,add_zero] at bracket
  exact (mul_eq_zero.mp bracket).resolve_right nv

abbrev frozen (δ : Diff L) := constants (constantsOf δ).subtype

theorem mem_fixed (δ : Diff L) {x : L} (h : δ.D x = 0) : (frozen δ).mem x :=
  ⟨⟨x,h⟩,rfl⟩

structure Motion (a b : Stage L) where
  δ : Diff L
  I : L
  sq : I*I = -1
  coeff : L
  first : Fixed (frozen δ) a
  second : Fixed (frozen δ) b
  magA : δ.D (dot a.u a.u) = 0
  magB : δ.D (dot b.u b.u) = 0
  source : δ.D (phase I a.u) = phase I a.u
  target : δ.D (phase I b.u) = coeff * phase I b.u
  constant : δ.D coeff = 0

namespace Motion
variable [CharZero L] {a b : Stage L} (w : Motion a b)

theorem imaginary : w.δ.D w.I = 0 := by
  have e := w.δ.mul w.I w.I
  have n : w.I ≠ 0 := by
    intro h
    have q := w.sq
    rw [h,zero_mul] at q
    exact neg_ne_zero.mpr one_ne_zero q.symm
  rw [w.sq,← zero_sub,w.δ.sub,w.δ.one,w.δ.zero] at e
  apply mul_left_cancel₀ n
  grind

omit [CharZero L] in
theorem moving (ga : StageGeneric a) : ¬ (frozen w.δ).mem (phase w.I a.u) := by
  rintro ⟨z,e⟩
  have h : w.δ.D (phase w.I a.u) = 0 := e ▸ (show w.δ.D ((constantsOf w.δ).subtype z) = 0 from z.property)
  exact phase_ne w.sq ga.u2 (w.source.symm.trans h)

def Algebraic (w : Motion a b) : Prop :=
  IsAlgebraic (constantsOf w.δ)⟮phase w.I a.u⟯ (phase w.I b.u)

theorem pair (ga : StageGeneric a) (gb : StageGeneric b) (alg : w.Algebraic ∧ w.coeff ≠ 0) :
    PhasePair (constantsOf w.δ).subtype a b := by
  obtain ⟨m,n,c,mp,nn,he⟩ := commensurate w.δ (phase_ne w.sq ga.u2) (phase_ne w.sq gb.u2)
    w.source w.target w.constant alg.2 alg.1
  let i : constantsOf w.δ := ⟨w.I,w.imaginary⟩
  have hi : i*i = -1 := by apply Subtype.ext; exact w.sq
  exact ⟨w.first,w.second,mem_fixed _ w.magA,mem_fixed _ w.magB,i,m,n,c,hi,mp,nn,w.moving ga,he⟩

variable [IsAlgClosed L]
theorem earlier (ga : StageGeneric a) (gb : StageGeneric b) (alg : w.Algebraic ∧ w.coeff ≠ 0)
    (c : Stage L) (freeze : w.δ.D (indexSq c) = 0) : Earlier a b c := by
  have := constant_closed w.δ
  obtain ⟨φ,hφ,z,f,v⟩ := (w.pair ga gb alg).earlier ga gb
  refine ⟨constantsOf w.δ,inferInstance,inferInstance,inferInstance,φ,z,f,v,?_⟩
  rw [frozen_eq,hφ]
  exact mem_fixed _ freeze

theorem terminal (ga : StageGeneric a) (gb : StageGeneric b) (alg : w.Algebraic ∧ w.coeff ≠ 0) :
    TerminalPair a b := by
  have := constant_closed w.δ
  obtain ⟨φ,_,z⟩ := (w.pair ga gb alg).cover ga gb
  exact ⟨constantsOf w.δ,inferInstance,inferInstance,inferInstance,φ,z⟩

#print axioms frozenRate
#print axioms imaginary
#print axioms moving
#print axioms pair
#print axioms earlier
#print axioms terminal
end Motion
end Wedge.Flow
