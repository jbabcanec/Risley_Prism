import Mathlib.RingTheory.Derivation.Basic
import Mathlib.FieldTheory.Perfect
import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure
import Mathlib.RingTheory.AlgebraicIndependent.Transcendental
import Mathlib.FieldTheory.IntermediateField.Adjoin.Basic
import PhaseBridge
import EulerExponents

open Wedge.EulerExponents Wedge.Passive
open scoped IntermediateField

/-! Rationality in a one-variable function-field extension: the
algebraic relation is derived over the frozen field, without choosing
a real chart or evaluating a polynomial at a special parameter. -/
namespace Wedge.SliceAlgebra
variable {F K : Type} [Field F] [Field K] [CharZero K] [Algebra F K]
local notation "Diff" => Wedge.EulerExponents.Derivation

omit [CharZero K] in
private theorem total_eq_sum {ι : Type} (f : ι → K) (l : List ι) :
    total f l = (l.map f).sum := by
  induction l with
  | nil => rfl
  | cons i l h => rw [total,List.map_cons,List.sum_cons,h]

private def pair (t y : K) (i : Bool) : K := if i then t else y

private theorem exponent_inj (r : K) (irr : ¬ RationalExponent r)
    (i j : Bool →₀ ℕ) (eq : (i true:K)+(i false:K)*r=(j true:K)+(j false:K)*r) : i=j := by
  by_cases e : i=j
  · exact e
  exfalso
  apply irr
  apply collision r ((i true:ℤ),(i false:ℤ)) ((j true:ℤ),(j false:ℤ))
  · intro same
    simp only [Prod.mk.injEq,Int.ofNat_inj] at same
    apply e
    apply Finsupp.ext
    intro b
    cases b
    · exact same.2
    · exact same.1
  · simp only [Int.cast_natCast]
    exact eq

/-- An irrational eigenvalue would make the two coordinates algebraically
independent, even over an arbitrary subfield annihilated by the derivation. -/
theorem pairIndependent (δ : Diff K) {r t y : K} (irr : ¬ RationalExponent r)
    (frozen : ∀ z : F, δ.D (algebraMap F K z)=0)
    (nt : t ≠ 0) (ny : y ≠ 0) (dr : δ.D r=0) (dt : δ.D t=t) (dy : δ.D y=r*y) :
    AlgebraicIndependent F (pair t y) := by
  classical
  apply algebraicIndependent_iff.mpr
  intro p zero
  let term := fun i : Bool →₀ ℕ =>
    algebraMap F K (MvPolynomial.coeff i p) * t^(i true) * y^(i false)
  let rate := fun i : Bool →₀ ℕ => (i true:K)+(i false:K)*r
  have sum : total term p.support.toList = 0 := by
    rw [total_eq_sum, ← List.sum_toFinset term p.support.nodup_toList, Finset.toList_toFinset]
    rw [p.as_sum,map_sum] at zero
    apply Eq.trans _ zero
    apply Finset.sum_congr rfl
    intro i _
    rw [MvPolynomial.aeval_monomial,Finsupp.prod_fintype _ _ (by intro j; exact pow_zero _),
      Fintype.prod_bool]
    exact mul_assoc _ _ _
  have ev (i : Bool →₀ ℕ) : δ.D (term i) = rate i * term i := by
    exact termEigen δ r t y dt dy (fun _ => algebraMap F K (MvPolynomial.coeff i p))
      (i true,i false) (frozen _)
  have const (i : Bool →₀ ℕ) : δ.D (rate i)=0 := by
    unfold rate
    rw [δ.add,δ.mul,δ.nat,δ.nat,dr]
    simp
  have vanishes := independent δ rate p.support.toList p.support.nodup_toList
    (fun i _ j _ => exponent_inj r irr i j) (fun i _ => const i) term (fun i _ => ev i) sum
  apply MvPolynomial.support_eq_empty.mp
  apply Finset.eq_empty_of_forall_notMem
  intro i hi
  have nz := (map_ne_zero_iff _ (algebraMap F K).injective).mpr
    (MvPolynomial.mem_support_iff.mp hi)
  exact mul_ne_zero (mul_ne_zero nz (pow_ne_zero _ nt)) (pow_ne_zero _ ny)
    (vanishes i (Finset.mem_toList.mpr hi))

/-- No preselected polynomial is required. Algebraicity over F(t)
alone suffices, so generic denominators need no pointwise evaluation. -/
theorem fromAlgebraic (δ : Diff K) {r t y : K}
    (frozen : ∀ z : F, δ.D (algebraMap F K z)=0)
    (nt : t ≠ 0) (ny : y ≠ 0) (dr : δ.D r=0) (dt : δ.D t=t) (dy : δ.D y=r*y)
    (alg : IsAlgebraic F⟮t⟯ y) : RationalExponent r := by
  by_contra irr
  have indep := pairIndependent δ irr frozen nt ny dr dt dy
  have tr := indep.transcendental_adjoin (s := {true}) (i := false) (by simp)
  rw [Set.image_singleton] at tr
  exact tr (IntermediateField.isAlgebraic_adjoin_iff.mp alg)

#print axioms fromAlgebraic
end Wedge.SliceAlgebra

namespace Wedge.SliceAlgebra
variable {F K : Type} [Field F] [Field K] [CharZero K] [Algebra F K]
local notation "Diff" => Wedge.EulerExponents.Derivation

omit [CharZero K] in
theorem frozenClosure (δ : Diff K) {S : Set K}
    (dF : ∀ z : F, δ.D (algebraMap F K z)=0)
    (ds : ∀ x ∈ S, δ.D x=0) :
    ∀ z : IntermediateField.adjoin F S, δ.D (algebraMap (IntermediateField.adjoin F S) K z)=0 := by
  intro z
  rw [IntermediateField.algebraMap_apply]
  apply IntermediateField.adjoin_induction F (s := S) (p := fun x _ => δ.D x=0) ds dF _ _ _ z.property
  · intro x y _ _ hx hy
    rw [δ.add,hx,hy,add_zero]
  · intro x _ dx
    by_cases h : x=0
    · rw [h,inv_zero,δ.zero]
    have eq := δ.mul x x⁻¹
    rw [mul_inv_cancel₀ h,δ.one,dx,zero_mul,zero_add] at eq
    exact (mul_eq_zero.mp eq.symm).resolve_left h
  · intro x y _ _ hx hy
    rw [δ.mul,hx,hy,zero_mul,mul_zero,add_zero]

/-- On a generic algebraic graph extension, freeze all parameters except
one without exceptional-point specialization. -/
theorem fromGraph (δ : Diff K) (S : Set K) {r t y : K}
    (dF : ∀ z : F, δ.D (algebraMap F K z)=0)
    (ds : ∀ x ∈ S, x ≠ t → δ.D x=0) (ht : t ∈ S)
    (nt : t ≠ 0) (ny : y ≠ 0) (dr : δ.D r=0) (dt : δ.D t=t) (dy : δ.D y=r*y)
    (alg : IsAlgebraic (IntermediateField.adjoin F S) y) : RationalExponent r := by
  let rest := S \ {t}
  have freeze : ∀ x ∈ rest, δ.D x=0 := fun x hx => ds x hx.1 hx.2
  apply fromAlgebraic δ (frozenClosure δ dF freeze) nt ny dr dt dy
  change IsAlgebraic ((IntermediateField.adjoin (IntermediateField.adjoin F rest) ({t} : Set K)).restrictScalars F) y
  rw [IntermediateField.adjoin_adjoin_left]
  have e : rest ∪ {t} = S := by
    ext x
    by_cases same : x=t
    · simp [same,ht]
    · simp [rest,same]
  rw [e]
  exact alg

#print axioms fromGraph
end Wedge.SliceAlgebra

namespace Wedge.SliceAlgebra
variable {F K : Type} [Field F] [Field K] [Algebra F K]
local notation "Diff" => Wedge.EulerExponents.Derivation

def bracket (δ η : Diff K) : Diff K where
  D x := δ.D (η.D x) - η.D (δ.D x)
  add := by
    intro x y
    rw [η.add,δ.add,δ.add,η.add]
    grind only
  mul := by
    intro x y
    rw [η.mul,δ.add,δ.mul,δ.mul,δ.mul,η.add,η.mul,η.mul]
    grind only

/-- A derivation vanishing on a subfield vanishes on every separable
algebraic extension. Here finite dimension and characteristic zero give
separability. -/
theorem algebraicZero [CharZero F] [FiniteDimensional F K] (δ : Diff K)
    (zero : ∀ c : F, δ.D (algebraMap F K c)=0) (x : K) : δ.D x=0 := by
  let D : K →ₗ[F] K := {
    toFun := δ.D
    map_add' := δ.add
    map_smul' := by
      intro c z
      change δ.D (c • z) = c • δ.D z
      rw [Algebra.smul_def,Algebra.smul_def,δ.mul,zero,zero_mul,zero_add] }
  let d : _root_.Derivation F K K := _root_.Derivation.mk' D (by
    intro a b
    change δ.D (a*b)=a*δ.D b+b*δ.D a
    rw [δ.mul, mul_comm (δ.D a), add_comm])
  have sep : (minpoly F x).Separable := Algebra.IsSeparable.isSeparable F x
  have ne := sep.aeval_derivative_ne_zero (minpoly.aeval F x)
  have eq := d.map_aeval (minpoly F x) x
  rw [minpoly.aeval,map_zero,smul_eq_mul] at eq
  exact (mul_eq_zero.mp eq.symm).resolve_left ne

/-- Normalized partial Euler fields on the original parameters. Each
annihilates the scalar field and the other generators. No commutation
law is assumed on the ambient extension or on the competing chart. -/
structure EulerAt (F : Type) [Field F] [Algebra F K] (S : Set K) (t : K) where
  δ : Diff K
  base : ∀ c : F, δ.D (algebraMap F K c)=0
  other : ∀ x ∈ S, x ≠ t → δ.D x=0
  self : δ.D t=t
  mem : t ∈ S
  nz : t ≠ 0

variable [CharZero K] {S : Set K} {t u : K}

theorem commute [FiniteDimensional (IntermediateField.adjoin F S) K]
    (P : EulerAt F S t) (Q : EulerAt F S u) (ne : t ≠ u) (x : K) :
    P.δ.D (Q.δ.D x) = Q.δ.D (P.δ.D x) := by
  have dF : ∀ c : F, (bracket P.δ Q.δ).D (algebraMap F K c) = 0 := by
    intro c
    simp only [bracket,P.base,Q.base,P.δ.zero,Q.δ.zero,sub_self]
  have ds : ∀ y ∈ S, (bracket P.δ Q.δ).D y=0 := by
    intro y hy
    change P.δ.D (Q.δ.D y)-Q.δ.D (P.δ.D y)=0
    by_cases yp : y=t
    · subst y
      rw [Q.other _ hy ne,P.δ.zero,P.self,Q.other _ hy ne,sub_self]
    by_cases yq : y=u
    · subst y
      rw [P.other _ hy yp,Q.δ.zero,Q.self,P.other _ hy yp,sub_self]
    rw [P.other _ hy yp,Q.other _ hy yq,P.δ.zero,Q.δ.zero,sub_self]
  exact sub_eq_zero.mp (algebraicZero _ (frozenClosure _ dF ds) x)

theorem crossRate [FiniteDimensional (IntermediateField.adjoin F S) K]
    (P : EulerAt F S t) (Q : EulerAt F S u) (ne : t ≠ u) {y z r : K}
    (ny : y ≠ 0) (nz : z ≠ 0)
    (phase : P.δ.D y=r*y) (speed : Q.δ.D z=r*z) (cross : P.δ.D z=0) :
    RationalExponent r := by
  have eq := commute P Q ne z
  rw [cross,Q.δ.zero,speed,P.δ.mul,cross,mul_zero,add_zero] at eq
  have dr := (mul_eq_zero.mp eq).resolve_right nz
  exact fromGraph P.δ S P.base P.other P.mem P.nz ny dr P.self phase
    (IsAlgebraic.of_finite _ _)

#print axioms algebraicZero
#print axioms commute
#print axioms crossRate
end Wedge.SliceAlgebra

namespace Wedge.SliceAlgebra
variable {F K : Type} [Field F] [Field K] [CharZero K] [Algebra F K]
variable {I H V : Type} [DecidableEq I] [Zero H] [AddCommMonoid V]
variable {D : V → V} {S : Set K}
local notation "Diff" => Wedge.EulerExponents.Derivation

def logarithmic (δ : Diff K) (v : I → K) (j : I) : K := δ.D (v j) / v j

/-- Chain rule in the competing chart. Hardware-coordinate derivatives
are unrestricted. Phase and speed coordinates are multiplicative,
so their variations are given by logarithmic derivatives. -/
def Chain (Y : Blocks H (I → K) D) (δ : Diff K) (y z : I → K) (v : V) : Prop :=
  ∃ h, Y.J h (logarithmic δ y) (logarithmic δ z) = v

theorem rationalChange [FiniteDimensional (IntermediateField.adjoin F S) K]
    (X Y : Blocks H (I → K) D)
    (rx : X.Independent) (ry : Y.Independent) (same : ∀ v, X.tangent v ↔ Y.tangent v)
    (t u y z : I → K) (P : ∀ i, EulerAt F S (t i)) (Q : ∀ i, EulerAt F S (u i))
    (distinct : ∀ i, t i ≠ u i) (ny : ∀ j, y j ≠ 0) (nz : ∀ j, z j ≠ 0)
    (ph : ∀ i, Chain Y (P i).δ y z (X.B (Pi.single i 1)))
    (sp : ∀ i, Chain Y (Q i).δ y z (X.J 0 0 (Pi.single i 1))) :
    ∃ T : (I → K) → (I → K), Function.Bijective T ∧
      (∀ p, X.B p = Y.B (T p)) ∧ (∀ p, X.J 0 0 p = Y.J 0 0 (T p)) ∧
      (∀ i j, RationalExponent (T (Pi.single i 1) j)) := by
  obtain ⟨T,inj,surj,matchP,matchQ⟩ := X.common_change Y rx ry same
  refine ⟨T,⟨fun _ _ => inj _ _,surj⟩,matchP,matchQ,?_⟩
  intro i j
  obtain ⟨a,pa⟩ := ph i
  obtain ⟨b,pb⟩ := sp i
  rw [matchP,← Y.phase_J] at pa
  rw [matchQ] at pb
  obtain ⟨_,pRate,pZero⟩ := Y.J_injective ry pa
  obtain ⟨_,_,sRate⟩ := Y.J_injective ry pb
  apply crossRate (P i) (Q i) (distinct i) (ny j) (nz j)
  · exact (div_eq_iff (ny j)).mp (congrFun pRate j)
  · exact (div_eq_iff (nz j)).mp (congrFun sRate j)
  · have h : (P i).δ.D (z j) / (z j) = 0 := congrFun pZero j
    rw [div_eq_iff (nz j),zero_mul] at h
    exact h

#print axioms rationalChange
end Wedge.SliceAlgebra

namespace Wedge.SliceAlgebra
variable {F K : Type} [Field F] [Field K] [CharZero K] [Algebra F K]
variable {I H V : Type} [DecidableEq I] [Zero H] [AddCommMonoid V] [Module K V]
variable {D : V → V} {S : Set K}

/-- Rationality of every matrix entry of the common invertible linear
change. The finite graph hypothesis refers to the whole original
parameter field rather than to a prescribed one-dimensional slice. -/
theorem rationalLinear [FiniteDimensional (IntermediateField.adjoin F S) K]
    (X Y : Blocks H (I → K) D)
    (rx : X.Independent) (ry : Y.Independent) (same : ∀ v, X.tangent v ↔ Y.tangent v)
    (t u y z : I → K) (P : ∀ i, EulerAt F S (t i)) (Q : ∀ i, EulerAt F S (u i))
    (distinct : ∀ i, t i ≠ u i) (ny : ∀ j, y j ≠ 0) (nz : ∀ j, z j ≠ 0)
    (ph : ∀ i, Chain Y (P i).δ y z (X.B (Pi.single i 1)))
    (sp : ∀ i, Chain Y (Q i).δ y z (X.J 0 0 (Pi.single i 1)))
    (xa : ∀ p q, X.B (p+q)=X.B p + X.B q) (ya : ∀ p q, Y.B (p+q)=Y.B p + Y.B q)
    (xs : ∀ (a : K) p, X.B (a • p)=a • X.B p) (ys : ∀ (a : K) p, Y.B (a • p)=a • Y.B p) :
    ∃ T : (I → K) ≃ₗ[K] (I → K),
      (∀ p, X.B p = Y.B (T p)) ∧ (∀ p, X.J 0 0 p = Y.J 0 0 (T p)) ∧
      (∀ i j, RationalExponent (T (Pi.single i 1) j)) := by
  obtain ⟨T,bj,hp,hs,r⟩ := rationalChange X Y rx ry same t u y z P Q distinct ny nz ph sp
  obtain ⟨add,scale⟩ := X.change_linear Y (fun (a : K) p => a • p)
    (fun (a : K) v => a • v) ry hp xa ya xs ys
  let L : (I → K) →ₗ[K] (I → K) := { toFun := T, map_add' := add, map_smul' := scale }
  exact ⟨LinearEquiv.ofBijective L bj,hp,hs,r⟩

#print axioms rationalLinear
end Wedge.SliceAlgebra
