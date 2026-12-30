import MixedCoordinate
import MixedLine

/-! A variable level cannot yield a square after adjoining all
constants. The moving quantity has infinitely many translates in a
single finite extension if such a square exists. -/
noncomputable section
namespace Wedge.Mixed
open Wedge.Cover Wedge.Flow Wedge.Graph Wedge.LastAxis Wedge.Angular Wedge.Terminal
open Wedge.OpticalDescent Wedge.Radicals Wedge.Ordered Wedge.Impact Wedge.Spatial
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2400000
set_option maxRecDepth 4500
variable {L : Type} [Field L]

open IntermediateField Wedge.RotorRadical Wedge.GlassLevels Wedge.SplitLevels
variable [IsAlgClosed L] {C F : Subfield L} {x y g v r : L}

theorem finite_translates (sub : F ≤ C) (tx : Transcendental C x)
    (cg : g ∈ C) (ng : g ∉ line F x) (mem : r ∈ composite C (line F x)) :
    ∃ (K : Subfield L) (φ : RatFunc K →+* L) (α : ℕ → L →+* L),
      emb φ = K.subtype ∧ φ RatFunc.X = g ∧
      (∀ n, α n g = g) ∧ (∀ n, α n x = x+n) ∧
      (∀ n, ∀ w ∈ line F x, α n w ∈ K) ∧
      (let _ := φ.toAlgebra; Bounded (RatFunc K) α r) := by
  let : IsAlgClosed (line F x) := line_closed F x
  obtain ⟨K,le,ck,nk,alg⟩ := coordinate (F:=line F x) (x:=g) (fun h => ng (field_mem h))
  obtain ⟨φ,e,p⟩ := make_parameter K.subtype g (by
    rintro ⟨u,rfl⟩; exact nk u.property)
  obtain ⟨α,fix,shift⟩ := translations tx
  have keep (n : ℕ) (w : L) (hw : w ∈ line F x) : α n w ∈ K := by
    apply line_map (α n) _ _ hw
    · intro z hz
      rw [fix n z (sub hz)]
      exact le (line_base _ _ hz)
    · rw [shift]
      exact K.add_mem (le (line_self _ _)) (natCast_mem K _)
  refine ⟨K,φ,α,e,p,fun n => fix n g cg,shift,keep,?_⟩
  let : Algebra (RatFunc K) L := φ.toAlgebra
  have al := alg φ e p
  apply Bounded.adjoined (S:=(line F x : Set L)) fix al.isAlgebraic _ mem
  intro w hw
  apply Bounded.inside
  intro n
  exact ⟨RatFunc.C ⟨α n w,keep n w hw⟩,DFunLike.congr_fun e _⟩

variable [CharZero L]

theorem glass_nonsquare (sub : F ≤ C) (tx : Transcendental C x)
    (cg : g ∈ C) (ng : g ∉ line F x) (sq : r*r = x-g) :
    r ∉ composite C (line F x) := by
  intro mem
  obtain ⟨K,φ,α,e,p,f,s,k,b⟩ := finite_translates sub tx cg ng mem
  let : Algebra (RatFunc K) L := φ.toAlgebra
  obtain ⟨E,fd,inside⟩ := b
  let z : ℕ → K := fun n => ⟨α n x,k n x (line_self _ _)⟩
  have inj : Function.Injective z := by
    intro n m eq
    have h : α n x = α m x := congrArg Subtype.val eq
    rw [s,s] at h
    exact Nat.cast_injective (add_left_cancel h)
  apply Set.infinite_range_of_injective inj
  apply (finiteExceptional K E).subset
  rintro _ ⟨n,rfl⟩
  refine ⟨(⟨α n r,inside n⟩:E),?_⟩
  apply E.val.injective
  change α n r * α n r = φ (rad (z n))
  rw [← map_mul,sq,map_sub,f,rad,map_sub,p]
  change α n x - g = emb φ (z n) - g
  rw [e]
  rfl

theorem split_nonsquare (sub : F ≤ C) (tx : Transcendental C x)
    (cg : g ∈ C) (ng : g ∉ line F x) (hy : y ∈ line F x) (hv : v ∈ line F x)
    (nv : v ≠ 0) (ne : x ≠ y) (sq : r*r = v*(g-x)*(g-y)) :
    r ∉ composite C (line F x) := by
  intro mem
  obtain ⟨K,φ,α,e,p,f,s,k,b⟩ := finite_translates sub tx cg ng mem
  let : Algebra (RatFunc K) L := φ.toAlgebra
  obtain ⟨E,fd,inside⟩ := b
  let z : ℕ → K := fun n => ⟨α n x,k n x (line_self _ _)⟩
  have inj : Function.Injective z := by
    intro n m eq
    have h : α n x = α m x := congrArg Subtype.val eq
    rw [s,s] at h
    exact Nat.cast_injective (add_left_cancel h)
  apply Set.infinite_range_of_injective inj
  apply (finiteBad K E).subset
  rintro _ ⟨n,rfl⟩
  let a : K := ⟨α n v,k n v hv⟩
  let d : K := ⟨α n y,k n y hy⟩
  have na : a ≠ 0 := fun h => (map_ne_zero (α n)).mpr nv (congrArg Subtype.val h)
  have nd : z n ≠ d := fun h => ne ((α n).injective (congrArg Subtype.val h))
  refine ⟨a,d,na,nd,(⟨α n r,inside n⟩:E),?_⟩
  apply E.val.injective
  change α n r * α n r = φ (splitRad a (z n) d)
  rw [← map_mul,sq,splitRad,rad,rad]
  simp only [map_mul,map_sub,p,f]
  change α n v*(g-α n x)*(g-α n y) = emb φ a * (emb φ (z n)-g) * (emb φ d-g)
  rw [e]
  change α n v*(g-α n x)*(g-α n y) = α n v * (α n x-g) * (α n y-g)
  ring

#print axioms split_nonsquare
#print axioms finite_translates
#print axioms glass_nonsquare
end Wedge.Mixed
