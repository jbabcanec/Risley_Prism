import EulerExponents
import RotorAlignment

/-! Derivation of sparse independence from the rotation differential
equations.  -/
namespace Wedge.RotorAlignment
open Lean.Grind Wedge.Terminal Wedge.Radicals Wedge.EulerExponents
attribute [local instance] Semiring.natCast Ring.intCast
variable {K : Type} [Field K] {C : Base K}

/-- The angle derivative, with the frozen field in its kernel. -/
structure Clock (C : Base K) where
  δ : Derivation K
  frozen : ∀ {a}, C.mem a → δ.D a=0
  f : Int → K × K
  origin : f 0=(1,0)
  cosDiff : ∀ i j, dot (f i) (f j) = (f (j-i)).1
  sinDiff : ∀ i j, det (f i) (f j) = (f (j-i)).2
  cosD : ∀ i, δ.D (f i).1=0-(i:K)*(f i).2
  sinD : ∀ i, δ.D (f i).2=(i:K)*(f i).1

private theorem second (L : Clock C) (i : Int) {a : K × K} (ca : C.vec a) :
    L.δ.D (L.δ.D (dot a (L.f i))) = (0-(i:K)*(i:K))*dot a (L.f i) := by
  unfold dot
  simp only [L.δ.add,L.δ.sub,L.δ.mul,L.frozen ca.1,L.frozen ca.2,L.δ.zero,
    L.δ.int,L.cosD,L.sinD]
  grind only

private theorem isolate (δ : Derivation K) (x y z d a b c : K)
    (da : δ.D a=0) (db : δ.D b=0) (dc : δ.D c=0) (dd : δ.D d=0)
    (ex : δ.D (δ.D x)=a*x) (ey : δ.D (δ.D y)=b*y) (ez : δ.D (δ.D z)=c*z)
    (eq : x+y+z+d=0) : a*((a-b)*((a-c)*x))=0 := by
  have hh := congrArg (fun w => δ.D (δ.D w)) eq
  simp only [δ.add,ex,ey,ez,dd,δ.zero] at hh
  have h2 := congrArg (fun w => δ.D (δ.D w)) hh
  simp only [δ.add,δ.mul,da,db,dc,δ.zero,Semiring.zero_mul,AddCommMonoid.zero_add,ex,ey,ez] at h2
  have h3 := congrArg (fun w => δ.D (δ.D w)) h2
  simp only [δ.add,δ.mul,da,db,dc,δ.zero,Semiring.zero_mul,AddCommMonoid.zero_add,ex,ey,ez] at h3
  grind only

private theorem flat (L : Clock C) (i : Int) (ni : (i:K) ≠ 0)
    {a : K × K} (ca : C.vec a) (v : dot a (L.f i)=0) : a=(0,0) := by
  have d := congrArg L.δ.D v
  simp only [dot,L.δ.add,L.δ.mul,L.frozen ca.1,L.frozen ca.2,L.cosD,L.sinD,L.δ.zero] at d
  have norm := L.cosDiff i i
  rw [Int.sub_self,L.origin] at norm
  have g : (i:K)*det a (L.f i)=0 := by unfold det; grind only
  have f := (Field.of_mul_eq_zero g).resolve_left ni
  simp only [dot,det,Prod.ext_iff] at v norm f ⊢
  grind only

variable [IsCharP K 0]
private theorem nz {i : Int} (ne : i ≠ 0) : (i:K) ≠ 0 := by
  intro eq
  have z := (IsCharP.intCast_eq_zero_iff 0 i).mp eq
  simp only [Int.cast_ofNat_Int, Int.emod_zero] at z
  exact ne z

private theorem distinct {i j : Int} (ne : i ≠ j) (ng : i ≠ -j) :
    (0-(i:K)*(i:K))-(0-(j:K)*(j:K)) ≠ 0 := by
  intro h
  have d : ((i-j:Int):K)*((i+j:Int):K)=0 := by
    rw [Ring.intCast_sub,Ring.intCast_add]
    grind only
  exact nz (i:=i+j) (by omega) ((Field.of_mul_eq_zero d).resolve_left (nz (by omega)))

/-- The isolated frequency assumption follows from the elementary
differential identities in characteristic zero. -/
def Clock.harmonics (L : Clock C) : Harmonics C where
  f := L.f
  origin := L.origin
  cosDiff := L.cosDiff
  sinDiff := L.sinDiff
  sparse := by
    intro i j k hi a b c d ca cb cc cd eq
    obtain ⟨nonzero,ij,ij',ik,ik'⟩ := hi
    have frozen (r : Int) : L.δ.D (0-(r:K)*(r:K))=0 := by
      rw [L.δ.sub,L.δ.zero,L.δ.mul,L.δ.int]
      grind only
    have q := isolate L.δ _ _ _ _ _ _ _ (frozen i) (frozen j) (frozen k) (L.frozen cd)
      (second L i ca) (second L j cb) (second L k cc) eq
    have ni := nz (K:=K) nonzero
    have n : 0-(i:K)*(i:K) ≠ 0 := by
      intro h
      have p : (i:K)*(i:K)=0 := by grind only
      exact ni ((Field.of_mul_eq_zero p).resolve_left ni)
    have q' := (Field.of_mul_eq_zero q).resolve_left n
    have q'' := (Field.of_mul_eq_zero q').resolve_left (distinct ij ij')
    exact flat L i ni ca ((Field.of_mul_eq_zero q'').resolve_left (distinct ik ik'))

#print axioms Clock.harmonics
end Wedge.RotorAlignment
