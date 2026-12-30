import Init

/-! Rational exponents from polynomial relations, rank_bridge.md §5.

The Euler derivation acts on a field of germs. If t ≠ 0 and y ≠ 0
satisfy D t = t and D y = C y with D C = 0, the existence of a
nonzero polynomial relation in t,y over the constants implies C is
rational. In the intended application y = a t^C with D a = 0.
No analytic logarithm or choice of a power branch is needed here.
-/
namespace Wedge.EulerExponents
open Lean.Grind
attribute [local instance] Semiring.natCast Ring.intCast
universe u v
variable {K : Type u} [Field K] {ι : Type v}

structure Derivation (K : Type u) [Field K] where
  D : K → K
  add : ∀ x y, D (x+y)=D x+D y
  mul : ∀ x y, D (x*y)=D x*y+x*D y

namespace Derivation
variable (δ : Derivation K)

theorem zero : δ.D 0=0 := by
  have h := δ.add 0 0
  rw [Semiring.add_zero] at h
  grind only

theorem one : δ.D 1=0 := by
  have h := δ.mul 1 1
  rw [Semiring.mul_one] at h
  grind only

theorem sub (x y : K) : δ.D (x-y)=δ.D x-δ.D y := by
  have h := δ.add (x-y) y
  rw [show x-y+y=x by grind only] at h
  grind only

theorem nat (n : Nat) : δ.D (n : K)=0 := by
  induction n with
  | zero => rw [Semiring.natCast_zero,δ.zero]
  | succ n ih => rw [Semiring.natCast_succ,δ.add,ih,δ.one,Semiring.add_zero]

theorem eigenPower (x r : K) (h : δ.D x=r*x) (n : Nat) :
    δ.D (x^n) = (n:K)*r*x^n := by
  induction n with
  | zero => rw [Semiring.pow_zero,δ.one,Semiring.natCast_zero]; grind only
  | succ n ih =>
    rw [Semiring.pow_succ,δ.mul,ih,h,Semiring.natCast_succ]
    grind only

theorem int (n : Int) : δ.D (n:K)=0 := by
  have eq : n=(n.toNat:Int)-((-n).toNat:Int) := by omega
  rw [eq]
  rw [Ring.intCast_sub,Ring.intCast_natCast,Ring.intCast_natCast,δ.sub,δ.nat,δ.nat]
  grind only

end Derivation

/-- A finite relation with one entry for each label in the support. -/
def total (f : ι → K) : List ι → K
  | [] => 0
  | i::is => f i + total f is

private theorem totalZero (f : ι → K) (is : List ι) (zero : ∀ i ∈ is, f i=0) :
    total f is=0 := by
  induction is with
  | nil => rfl
  | cons i is ih =>
    rw [total,zero i (by simp),ih (by intro j hj; exact zero j (by simp [hj]))]
    grind only

private theorem shift (δ : Derivation K) (f r : ι → K) (is : List ι) (a : K)
    (eigen : ∀ i ∈ is, δ.D (f i)=r i*f i) :
    total (fun i => (r i-a)*f i) is = δ.D (total f is)-a*total f is := by
  induction is with
  | nil => rw [total,total,δ.zero]; grind only
  | cons i is ih =>
    rw [total,total,δ.add,eigen i (by simp),ih (by intro j hj; exact eigen j (by simp [hj]))]
    grind only

/-- Distinct constant eigenvalues give independent terms. Eliminate
the first label by D - r(first), then induct on the shorter relation. -/
theorem independent (δ : Derivation K) (r : ι → K) (ids : List ι)
    (nd : ids.Nodup) (inj : ∀ i ∈ ids, ∀ j ∈ ids, r i=r j → i=j)
    (constant : ∀ i ∈ ids, δ.D (r i)=0)
    (f : ι → K) (eigen : ∀ i ∈ ids, δ.D (f i)=r i*f i)
    (rel : total f ids=0) : ∀ i ∈ ids, f i=0 := by
  induction ids generalizing f with
  | nil => simp
  | cons i is ih =>
    obtain ⟨outside,nodup⟩ := List.nodup_cons.mp nd
    have tail : ∀ j ∈ is, j ∈ i::is := fun j h => List.mem_cons.mpr (Or.inr h)
    have head : i ∈ i::is := by simp
    have z := shift δ f r (i::is) (r i) eigen
    rw [rel,δ.zero,total] at z
    have reduced : total (fun j => (r j-r i)*f j) is=0 := by grind only
    have vanish := ih nodup
      (fun j hj k hk => inj j (tail j hj) k (tail k hk))
      (fun j hj => constant j (tail j hj))
      (fun j => (r j-r i)*f j) (by
        intro j hj
        rw [δ.mul,δ.sub,constant j (tail j hj),constant i head,eigen j (tail j hj)]
        grind only) reduced
    have rest : ∀ j ∈ is, f j=0 := by
      intro j hj
      apply (Field.of_mul_eq_zero (vanish j hj)).resolve_left
      intro eq
      have same := inj j (tail j hj) i head (by grind only)
      exact outside (same ▸ hj)
    rw [total,totalZero f is rest,Semiring.add_zero] at rel
    intro j hj
    rcases List.mem_cons.mp hj with e|h
    · exact e ▸ rel
    · exact rest j h


/-- The prime-field rationality conclusion, with an explicit witness
for a nonzero integer denominator. -/
def RationalExponent (C : K) : Prop :=
  ∃ p q : Int, q ≠ 0 ∧ (q:K) ≠ 0 ∧ C = (p:K)/(q:K)

variable [IsCharP K 0]

private theorem castNZ {n : Int} (h : n ≠ 0) : (n:K) ≠ 0 := by
  intro eq
  have z := (IsCharP.intCast_eq_zero_iff 0 n).mp eq
  simp only [Int.cast_ofNat_Int,Int.emod_zero] at z
  exact h z

/-- Equal exponents of two distinct monomials give an explicit
integer numerator and denominator. -/
theorem collision (C : K) (i j : Int × Int) (ne : i ≠ j)
    (eq : (i.1:K)+(i.2:K)*C=(j.1:K)+(j.2:K)*C) : RationalExponent C := by
  have num : ((j.1-i.1:Int):K) = ((i.2-j.2:Int):K)*C := by
    rw [Ring.intCast_sub,Ring.intCast_sub]
    grind only
  have den : i.2-j.2 ≠ 0 := by
    intro z
    have d : i.2=j.2 := by omega
    have n : j.1-i.1=0 := by
      by_cases h : j.1-i.1=0
      · exact h
      · rw [Ring.intCast_sub i.2 j.2,d] at num
        exact False.elim (castNZ (K:=K) h (by grind only))
    exact ne (Prod.ext (by omega) d)
  refine ⟨j.1-i.1,i.2-j.2,den,castNZ den,?_⟩
  rw [num, Field.div_eq_mul_inv,CommSemiring.mul_comm _ C,
    Semiring.mul_assoc,Field.mul_inv_cancel (castNZ den),Semiring.mul_one]

/-- Laurent version. This form accepts arbitrary nonzero eigenfunction
terms and integer pairs including negative exponents. -/
theorem fromEigenRelation (δ : Derivation K) (C : K) (ids : List (Int × Int))
    (nd : ids.Nodup)
    (dC : δ.D C=0)
    (f : Int × Int → K) (nonzero : ∃ i ∈ ids, f i ≠ 0)
    (eigen : ∀ i ∈ ids, δ.D (f i)=((i.1:K)+(i.2:K)*C)*f i)
    (rel : total f ids=0) : RationalExponent C := by
  by_cases yes : RationalExponent C
  · exact yes
  have inj : ∀ i ∈ ids, ∀ j ∈ ids,
      (i.1:K)+(i.2:K)*C=(j.1:K)+(j.2:K)*C → i=j := by
    intro i _ j _ eq
    by_cases e : i=j
    · exact e
    · exact False.elim (yes (collision C i j e eq))
  have constant : ∀ i ∈ ids, δ.D ((i.1:K)+(i.2:K)*C)=0 := by
    intro i _
    rw [δ.add,δ.mul,δ.int,δ.int,dC]
    grind only
  obtain ⟨i,hi,n⟩ := nonzero
  exact False.elim (n (independent δ (fun j => (j.1:K)+(j.2:K)*C) ids nd
    inj constant f eigen rel i hi))

def monomial (t y : K) (c : Nat × Nat → K) (i : Nat × Nat) : K :=
  c i * t^i.1 * y^i.2

omit [IsCharP K 0] in
/-- The derivative of each term is computed from the two coordinate
equations, including the constant term and pure powers. -/
theorem termEigen (δ : Derivation K) (C t y : K)
    (dt : δ.D t=t) (dy : δ.D y=C*y) (c : Nat × Nat → K)
    (i : Nat × Nat) (dc : δ.D (c i)=0) :
    δ.D (monomial t y c i) = ((i.1:K)+(i.2:K)*C)*monomial t y c i := by
  have h := δ.eigenPower t 1 (by rw [Semiring.one_mul,dt]) i.1
  unfold monomial
  rw [δ.mul,δ.mul,dc,h,δ.eigenPower y C dy i.2]
  grind only

/-- A genuine polynomial relation over the differential constants
forces the local exponent C to be rational. The input support is any
finite list of distinct exponent pairs, with at least one nonzero
coefficient. No linear-independence hypothesis is used. -/
theorem fromPolynomial (δ : Derivation K) (C t y : K)
    (nt : t ≠ 0) (ny : y ≠ 0)
    (dC : δ.D C=0) (dt : δ.D t=t) (dy : δ.D y=C*y)
    (ids : List (Nat × Nat)) (nd : ids.Nodup) (c : Nat × Nat → K)
    (dc : ∀ i ∈ ids, δ.D (c i)=0) (nonzero : ∃ i ∈ ids, c i ≠ 0)
    (rel : total (monomial t y c) ids=0) : RationalExponent C := by
  by_cases yes : RationalExponent C
  · exact yes
  have inj : ∀ i ∈ ids, ∀ j ∈ ids,
      (i.1:K)+(i.2:K)*C=(j.1:K)+(j.2:K)*C → i=j := by
    intro i _ j _ eq
    by_cases e : i=j
    · exact e
    · exfalso
      apply yes
      apply collision C ((i.1:Int),(i.2:Int)) ((j.1:Int),(j.2:Int))
      · intro same
        simp only [Prod.mk.injEq,Int.ofNat_inj] at same
        exact e (Prod.ext same.1 same.2)
      · simpa only [Ring.intCast_natCast] using eq
  have constant : ∀ i ∈ ids, δ.D ((i.1:K)+(i.2:K)*C)=0 := by
    intro i _
    rw [δ.add,δ.mul,δ.nat,δ.nat,dC]
    grind only
  have vanish := independent δ (fun i => (i.1:K)+(i.2:K)*C) ids nd inj constant
    (monomial t y c) (fun i hi => termEigen δ C t y dt dy c i (dc i hi)) rel
  obtain ⟨i,hi,n⟩ := nonzero
  have z := vanish i hi
  unfold monomial at z
  have a := (Field.of_mul_eq_zero z).resolve_right (fun h => ny (Field.of_pow_eq_zero y i.2 h))
  exact False.elim (nt (Field.of_pow_eq_zero t i.1 ((Field.of_mul_eq_zero a).resolve_left n)))

#print axioms independent
#print axioms fromEigenRelation
#print axioms fromPolynomial
end Wedge.EulerExponents
