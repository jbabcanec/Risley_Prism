import OrderedOptics
import Mathlib.Tactic.NormNum
import Mathlib.FieldTheory.Galois.Basic
import Mathlib.FieldTheory.AlgebraicClosure
import Mathlib.FieldTheory.Normal.Closure

/-! Descent from equality of conjugates. The record field F and the graph
field G have to be supplied along with the embedding in a normal extension.
The extension is allowed to contain more than one image of G. -/

namespace Wedge.Descent

variable {F G L : Type} [Field F] [Field G] [Field L] [Algebra F G] [Algebra F L]
    [IsGalois F L] [FiniteDimensional F L]

theorem recover (incl : G →ₐ[F] L) (v : G)
    (fixed : ∀ f g : G →ₐ[F] L, f v = g v) :
    ∃ q : F, algebraMap F G q = v := by
  have h : incl v ∈ (⊥ : IntermediateField F L) := by
    apply (IsGalois.mem_bot_iff_fixed _).mpr
    intro σ
    exact fixed (σ.toAlgHom.comp incl) incl
  obtain ⟨q,hq⟩ := IntermediateField.mem_bot.mp h
  exact ⟨q, incl.injective ((incl.commutes q).trans hq)⟩

theorem all_coordinates {I : Type} (incl : G →ₐ[F] L) (v : I → G)
    (fixed : ∀ f g : G →ₐ[F] L, ∀ i, f (v i) = g (v i)) :
    ∃ q : I → F, ∀ i, algebraMap F G (q i) = v i := by
  have existsQ (i : I) := recover incl (v i) (fun f g => fixed f g i)
  exact ⟨fun i => Classical.choose (existsQ i), fun i => Classical.choose_spec (existsQ i)⟩

#print axioms all_coordinates
end Wedge.Descent

namespace Wedge.Descent

/-- Equality under every embedding into an algebraic closure is sufficient
for descent from any finite graph field in characteristic zero. -/
theorem from_embeddings {F G : Type} [Field F] [Field G] [Algebra F G]
    [CharZero F] [FiniteDimensional F G] {I : Type} (v : I → G)
    (fixed : ∀ f g : G →ₐ[F] AlgebraicClosure F, ∀ i, f (v i) = g (v i)) :
    ∃ q : I → F, ∀ i, algebraMap F G (q i) = v i := by
  let L := AlgebraicClosure F
  let T := IntermediateField.normalClosure F G L
  let φ : G →ₐ[F] L := IsAlgClosed.lift
  have land (x : G) : φ x ∈ T := by
    exact (show φ.fieldRange ≤ T from le_iSup (fun f : G →ₐ[F] L => f.fieldRange) φ)
      (AlgHom.mem_fieldRange.mpr ⟨x,rfl⟩)
  let incl : G →ₐ[F] T := φ.codRestrict T.toSubalgebra land
  have : IsGalois F L := IsAlgClosure.isGalois F L
  have : IsGalois F T := IsGalois.normalClosure F G L
  have : FiniteDimensional F T := by
    unfold T
    infer_instance
  apply all_coordinates incl v
  intro f g i
  apply T.val.injective
  exact fixed (T.val.comp f) (T.val.comp g) i

#print axioms from_embeddings
end Wedge.Descent

/-! Coordinate descent for one physical-order triple. This is a conditional
link between optical rigidity and field descent. Supplying the slice fields
for arbitrary embeddings of the graph field remains necessary. -/
namespace Wedge.OpticalDescent
open Wedge.LastAxis Wedge.Ordered Wedge.Radicals Wedge.Angular Wedge.Spatial
open Wedge.RotorAlignment

structure Tick (K : Type) where
  a : Stage K
  b : Stage K
  c : Stage K

variable {K : Type} [Field K]

structure SliceWitness (X Y : Tick K) where
  C₁ : Base K
  C₂ : Base K
  C : Base K
  F₁ : Base K
  F₂ : Base K
  F : Base K
  U : Base K
  V : Base K
  R : Harmonics C
  m : Int
  n : Int
  h : K × K
  g : K × K
  d : K × K
  s : K
  t : K
  N : K
  M : K
  E : K
  G : K
  left : Stack X.a X.b X.c
  right : Stack Y.a Y.b Y.c
  first : Upstream C₁ F₁ X.a Y.a
  second : Upstream C₂ F₂ X.b Y.b
  last : HarmonicData C F X.c Y.c R m n h g d s t N M E G
  tower : SpatialData U V X.a X.b X.c Y.a Y.b
  screen : X.c.y = Y.c.y

theorem SliceWitness.equality [CharZero K] {X Y : Tick K} (w : SliceWitness X Y) :
    OrderedOptics X.a X.b X.c Y.a Y.b Y.c :=
  (recoverHarmonic w.left w.right w.first w.second w.last w.tower
    (by norm_num) (by norm_num) w.screen).2

/-- Coordinates required from one tick in §3 of the passive proof. -/
inductive Tag
  | firstX | firstY | secondX | secondY | thirdX | thirdY
  | firstGlass | secondGlass | thirdGlass
  | spacing | screenDistance | entryX | entryY | slopeX | slopeY

def value (X : Tick K) : Tag → K
  | .firstX => X.a.u.1
  | .firstY => X.a.u.2
  | .secondX => X.b.u.1
  | .secondY => X.b.u.2
  | .thirdX => X.c.u.1
  | .thirdY => X.c.u.2
  | .firstGlass => indexSq X.a
  | .secondGlass => indexSq X.b
  | .thirdGlass => indexSq X.c
  | .spacing => X.a.d
  | .screenDistance => X.c.d
  | .entryX => X.a.p.1
  | .entryY => X.a.p.2
  | .slopeX => X.a.r.1
  | .slopeY => X.a.r.2

theorem values_eq {X Y : Tick K} (o : OrderedOptics X.a X.b X.c Y.a Y.b Y.c) :
    ∀ i, value X i = value Y i := by
  obtain ⟨a,b,c,na,nb,nc,g,d,p,r⟩ := o.readout
  intro i
  cases i <;> simp only [value,a,b,c,na,nb,nc,g,d,p,r]

variable {F G L : Type} [Field F] [Field G] [Field L] [Algebra F G] [Algebra F L]

def mapStage (f : G →ₐ[F] L) (a : Stage G) : Stage L :=
  ⟨(f a.p.1, f a.p.2), (f a.q.1, f a.q.2), (f a.u.1, f a.u.2),
   f a.H, f a.Z, f a.d, f a.zeta⟩

def liftTick (f : G →ₐ[F] L) (X : Tick G) : Tick L :=
  ⟨mapStage f X.a, mapStage f X.b, mapStage f X.c⟩

theorem map_value (f : G →ₐ[F] L) (X : Tick G) (i : Tag) :
    f (value X i) = value (liftTick f X) i := by
  cases i <;> simp [value,liftTick,mapStage,indexSq,Wedge.Terminal.dot,
    Stage.r,Wedge.Terminal.inside]

/-- With the slice hypotheses for every conjugate pair, all ordered
invariants of all 17 ticks belong to F, the field of the observations. -/
theorem descend17 [CharZero F] [FiniteDimensional F G] (X : Fin 17 → Tick G)
    (slices : ∀ (f g : G →ₐ[F] AlgebraicClosure F), f ≠ g → ∀ k,
      Nonempty (SliceWitness (liftTick f (X k)) (liftTick g (X k)))) :
    ∃ q : Fin 17 × Tag → F, ∀ i, algebraMap F G (q i) = value (X i.1) i.2 := by
  apply Descent.from_embeddings (fun i : Fin 17 × Tag => value (X i.1) i.2)
  intro f g i
  by_cases e : f = g
  · rw [e]
  obtain ⟨w⟩ := slices f g e i.1
  rw [map_value, map_value]
  exact values_eq w.equality i.2

#print axioms SliceWitness.equality
#print axioms descend17
end Wedge.OpticalDescent
