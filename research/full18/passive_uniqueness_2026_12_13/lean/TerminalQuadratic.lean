import Init

/-! Last-prism recovery from the normalized line coordinate.

After the common center and the angular alignment in equation (4) of
optical_rigidity.md, the same nonzero component of y-c equals w k and
w' k'. Here w includes the flight factor and the direction component.
Both w and w' are rational functions of the rotor variable. This proof
compares the equations for k = H/Z - 1 directly, bypassing any comparison
of divisors on the rotor cover. It uses only cubic independence of x
over the constants and irrationality of the first kick over the rotor
field. All genericity and nonzero conditions are explicit.
-/
namespace Wedge.TerminalQuadratic
open Lean.Grind
universe u
variable {K : Type u} [Field K]

private theorem cancel {x y : K} (hn : x ≠ 0) (h : x*y = 0) : y = 0 :=
  (Field.of_mul_eq_zero h).resolve_left hn

private theorem eqOfMul {x y z : K} (hn : x ≠ 0) (h : x*y = x*z) : y = z := by
  have : y-z = 0 := cancel hn (by grind only)
  grind only

/-- A predicate selecting scalars in a subfield of the ambient field. -/
structure Scalars (K : Type u) [Field K] where
  mem : K → Prop
  one : mem 1
  add : ∀ {a b}, mem a → mem b → mem (a+b)
  sub : ∀ {a b}, mem a → mem b → mem (a-b)
  mul : ∀ {a b}, mem a → mem b → mem (a*b)
  div : ∀ {a b}, mem a → mem b → mem (a/b)

theorem Scalars.two (F : Scalars K) : F.mem 2 := by
  have h : (2:K) = 1+1 := by grind only
  rw [h]
  exact F.add F.one F.one

/-- Independence of 1, x, x², x³ over the frozen constants. -/
def CubicFree (F : Scalars K) (x : K) : Prop :=
  ∀ a b c d : K, F.mem a → F.mem b → F.mem c → F.mem d →
    a*x*x*x + b*x*x + c*x + d = 0 → a = 0 ∧ b = 0 ∧ c = 0 ∧ d = 0

private theorem separate (F : Scalars K) {k a b : K}
    (irr : ¬ F.mem k) (ha : F.mem a) (hb : F.mem b)
    (h : a*k+b=0) : a=0 ∧ b=0 := by
  by_cases hz : a = 0
  · exact ⟨hz, by grind only⟩
  have hdiv : (b-b-b)/a*a = b-b-b := Field.div_mul_cancel hz
  have eq : k = (b-b-b)/a := eqOfMul hz (by grind only)
  exact False.elim (irr (eq ▸ F.div (F.sub (F.sub hb hb) hb) ha))

/-- Constant term C = 1+r²-H⁻² after clearing (1+k)² in the axial
unit equation. A is a², N is n², and h2 is the squared length of h=r/a. -/
def kickC (A h2 N : K) := (1+A*h2)*(1-1/N)

def P (t b x : K) := t*x+b
def Q (t b x : K) := 2*t*x+t+b
def EqKick (p q k : K) : Prop := q*k*k+2*p*k+1=0

/-- Substitute z(1+k)=1 into the unit equation and divide by C. -/
theorem normalize (A C x z k : K) (nc : C ≠ 0)
    (kick : z*(1+k)=1)
    (unit : (1+A)*z*z - 2*(A*(1+x))*z + (C-1+A+2*A*x)=0) :
    EqKick (P (A/C) ((C-1)/C) x) (Q (A/C) ((C-1)/C) x) k := by
  have aux : (C-1+A+2*A*x)*k*k+2*(C-1+A*x)*k+C=0 := by
    have h := congrArg (fun y => y*(1+k)*(1+k)) unit
    grind only
  unfold EqKick P Q
  have t : A/C*C=A := Field.div_mul_cancel nc
  have b : (C-1)/C*C=C-1 := Field.div_mul_cancel nc
  apply cancel nc
  grind only

/-- The coefficient comparison for k' = l k. Only one irrational kick
is needed. The two equations have already been normalized to constant 1. -/
theorem compareKicks (F : Scalars K) (p q p' q' l k : K)
    (n2 : (2:K) ≠ 0) (irr : ¬ F.mem k)
    (hp : F.mem p) (hq : F.mem q) (hp' : F.mem p') (hq' : F.mem q')
    (hl : F.mem l) (left : EqKick p q k) (right : EqKick p' q' (l*k)) :
    q = q'*l*l ∧ p = p'*l := by
  unfold EqKick at left right
  have nq : q ≠ 0 := by
    intro eq
    have h := separate F irr (F.mul F.two hp) F.one (by grind only)
    exact Field.zero_ne_one h.2.symm
  have h := separate F irr
    (F.mul F.two (F.sub (F.mul hq (F.mul hp' hl)) (F.mul (F.mul (F.mul hq' hl) hl) hp)))
    (F.sub hq (F.mul (F.mul hq' hl) hl)) (by grind only)
  have a := cancel n2 h.1
  have b := h.2
  have eq : q = q'*l*l := by grind only
  exact ⟨eq, eqOfMul nq (by grind only)⟩

/-- Compare the leading two coefficients of p'² q - p² q'.
These two entries recover both normalized parameters. -/
theorem cubicComparison (F : Scalars K) (t b t' b' x : K)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (nt : t ≠ 0) (nt' : t' ≠ 0)
    (ht : F.mem t) (hb : F.mem b) (ht' : F.mem t') (hb' : F.mem b')
    (indep : CubicFree F x)
    (identity : P t' b' x * P t' b' x * Q t b x = P t b x * P t b x * Q t' b' x) :
    t = t' ∧ b = b' := by
  unfold P Q at identity
  have a := F.add ht hb
  have a' := F.add ht' hb'
  have y := F.mul F.two ht
  have y' := F.mul F.two ht'
  have v := F.mul ht ht
  have v' := F.mul ht' ht'
  have w := F.mul y hb
  have w' := F.mul y' hb'
  have u := F.mul hb hb
  have u' := F.mul hb' hb'
  have cs := indep _ _ _ _
    (F.sub (F.mul v' y) (F.mul v y'))
    (F.sub (F.add (F.mul v' a) (F.mul w' y)) (F.add (F.mul v a') (F.mul w y')))
    (F.sub (F.add (F.mul w' a) (F.mul u' y)) (F.add (F.mul w a') (F.mul u y')))
    (F.sub (F.mul u' a) (F.mul u a')) (by grind only)
  have lead := cs.1
  have top : 2*(t*(t'*(t'-t)))=0 := by grind only
  have d := cancel nt' (cancel nt (cancel n2 top))
  have eq : t' = t := by grind only
  have mid := cs.2.1
  rw [eq] at mid
  have sec : 3*(t*(t*(b'-b)))=0 := by grind only
  have e := cancel nt (cancel nt (cancel n3 sec))
  exact ⟨eq.symm, by grind only⟩

private theorem kickCoeffs (F : Scalars K) {t b x : K} (tt : F.mem t)
    (bb : F.mem b) (xx : F.mem x) : F.mem (P t b x) ∧ F.mem (Q t b x) :=
  ⟨F.add (F.mul tt xx) bb, F.add (F.add (F.mul (F.mul F.two tt) xx) tt) bb⟩

private theorem recoverNormalized (C F : Scalars K)
    (t b t' b' x w w' k k' : K)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (nt : t ≠ 0) (nt' : t' ≠ 0)
    (ht : C.mem t) (hb : C.mem b) (ht' : C.mem t') (hb' : C.mem b')
    (indep : CubicFree C x) (embedding : ∀ y, C.mem y → F.mem y)
    (hx : F.mem x) (hw : F.mem w) (hw' : F.mem w') (nw' : w' ≠ 0)
    (irr : ¬ F.mem k) (line : w*k=w'*k')
    (left : EqKick (P t b x) (Q t b x) k)
    (right : EqKick (P t' b' x) (Q t' b' x) k') :
    t=t' ∧ b=b' ∧ k=k' := by
  have hdiv : w/w'*w'=w := Field.div_mul_cancel nw'
  have rat : k' = (w/w')*k := eqOfMul nw' (by grind only)
  rw [rat] at right
  have c := kickCoeffs F (embedding _ ht) (embedding _ hb) hx
  have d := kickCoeffs F (embedding _ ht') (embedding _ hb') hx
  obtain ⟨eqQ,eqP⟩ := compareKicks F _ _ _ _ _ _ n2 irr c.1 c.2 d.1 d.2
    (F.div hw hw') left right
  have invariant : P t' b' x * P t' b' x * Q t b x =
      P t b x * P t b x * Q t' b' x := by
    rw [eqQ,eqP]
    grind only
  obtain ⟨et,eb⟩ := cubicComparison C _ _ _ _ _ n2 n3 nt nt'
    ht hb ht' hb' indep invariant
  have np : P t b x ≠ 0 := by
    intro bad
    unfold P at bad
    have zero : C.mem 0 := by
      have e : (0:K) = 1-1 := by grind only
      rw [e]
      exact C.sub C.one C.one
    exact nt (indep 0 0 t b zero zero ht hb (by grind only)).2.2.1
  rw [← et,← eb] at eqP
  have same : w/w'=1 := eqOfMul np (by grind only)
  rw [same,Semiring.one_mul] at rat
  exact ⟨et,eb,rat.symm⟩

private theorem divNZ {x y : K} (nx : x ≠ 0) (ny : y ≠ 0) : x/y ≠ 0 := by
  intro h
  have div : x/y*y=x := Field.div_mul_cancel ny
  exact nx (by rw [h, Semiring.zero_mul] at div; exact div.symm)

private theorem recoverAC (A A' C C' : K) (nc : C ≠ 0) (nc' : C' ≠ 0)
    (et : A/C=A'/C') (eb : (C-1)/C=(C'-1)/C') : C=C' ∧ A=A' := by
  have a : A/C*C=A := Field.div_mul_cancel nc
  have a' : A'/C'*C'=A' := Field.div_mul_cancel nc'
  have b : (C-1)/C*C=C-1 := Field.div_mul_cancel nc
  have b' : (C'-1)/C'*C'=C'-1 := Field.div_mul_cancel nc'
  rw [eb] at b
  have eq : C=C' := by grind only
  rw [et,eq] at a
  exact ⟨eq, a.symm.trans a'⟩

private theorem recoverGlass (A h2 N N' : K)
    (nc : kickC A h2 N ≠ 0) (nn : N ≠ 0) (nn' : N' ≠ 0)
    (eq : kickC A h2 N = kickC A h2 N') : N=N' := by
  unfold kickC at nc eq
  have base : 1+A*h2 ≠ 0 := by
    intro h
    exact nc (by rw [h, Semiring.zero_mul])
  have same := eqOfMul base eq
  have inv : 1/N = 1/N' := by grind only
  have h : 1/N*N=1 := Field.div_mul_cancel nn
  have h' : 1/N'*N'=1 := Field.div_mul_cancel nn'
  rw [inv] at h
  grind only

/-- Convert the axial unit equation into the form used by normalize.
The assumptions encode r² = A h2 and H²(1+r²) = N. -/
theorem axialUnit (A h2 N H x z : K)
    (nh : H ≠ 0) (nn : N ≠ 0) (index : H*H*(1+A*h2)=N)
    (unit : H*H*(A*h2+2*A*x*(1-z)+A*(1-z)*(1-z)+z*z)=1) :
    (1+A)*z*z - 2*(A*(1+x))*z + (kickC A h2 N-1+A+2*A*x)=0 := by
  have inv : 1/N*N=1 := Field.div_mul_cancel nn
  unfold kickC
  apply cancel nh
  apply cancel nh
  grind only

/-- If the normalized radical is not a rotor-field element then neither
is k. Here E/H = (1+A)z - A(1+x), with z=Z/H. -/
theorem irrationalKick (F : Scalars K) (A x z k E : K)
    (ha : F.mem A) (hx : F.mem x)
    (kick : z*(1+k)=1) (relation : E = (1+A)*z - A*(1+x))
    (irr : ¬ F.mem E) : ¬ F.mem k := by
  intro hk
  have nz : 1+k ≠ 0 := by
    intro bad
    rw [bad, Semiring.mul_zero] at kick
    exact Field.zero_ne_one kick
  have h : 1/(1+k)*(1+k)=1 := Field.div_mul_cancel nz
  have e : z=1/(1+k) := eqOfMul nz (by grind only)
  apply irr
  rw [relation,e]
  exact F.sub (F.mul (F.add F.one ha) (F.div F.one (F.add F.one hk)))
    (F.mul ha (F.add F.one hx))

/-- All inputs of one normalized last prism. The scalars A and N are
squared wedge slope and squared glass index. The scalar w is the chosen
component of B(r+u), z is Z/H and k is H/Z - 1. -/
structure Prism (K : Type u) where
  A : K
  N : K
  H : K
  z : K
  k : K
  w : K

/-- h2 and x are shared once the direction comparison in (4) is
established. The unit equation is |r+(1-z)u|²+z²=1/H² expanded
with r² = A h2, r·u = A x, and u² = A. -/
structure Valid (C F : Scalars K) (h2 x : K) (p : Prism K) : Prop where
  a : C.mem p.A
  n : C.mem p.N
  w : F.mem p.w
  na : p.A ≠ 0
  nn : p.N ≠ 0
  nh : p.H ≠ 0
  nc : kickC p.A h2 p.N ≠ 0
  index : p.H*p.H*(1+p.A*h2)=p.N
  kick : p.z*(1+p.k)=1
  unit : p.H*p.H*(p.A*h2+2*p.A*x*(1-p.z)+p.A*(1-p.z)*(1-p.z)+p.z*p.z)=1

theorem Valid.constant {C F : Scalars K} {h2 x : K} {p : Prism K}
    (hp : Valid C F h2 x p) (hh : C.mem h2) : C.mem (kickC p.A h2 p.N) :=
  C.mul (C.add C.one (C.mul hp.a hh)) (C.sub C.one (C.div C.one hp.n))

theorem Valid.normalized {C F : Scalars K} {h2 x : K} {p : Prism K}
    (hp : Valid C F h2 x p) :
    let c := kickC p.A h2 p.N
    EqKick (P (p.A/c) ((c-1)/c) x) (Q (p.A/c) ((c-1)/c) x) p.k :=
  normalize _ _ _ _ _ hp.nc hp.kick (axialUnit _ _ _ _ _ _ hp.nh hp.nn hp.index hp.unit)

/-- Direct recovery from the common centered spot coordinate. The
conclusions include agreement of the two z values, even for complex
branches, and agreement of the squared entrance momenta. -/
theorem terminalRecovery (C F : Scalars K) (h2 x : K) (p p' : Prism K)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (embedding : ∀ y, C.mem y → F.mem y)
    (hh : C.mem h2) (hx : F.mem x) (indep : CubicFree C x)
    (u : Valid C F h2 x p) (v : Valid C F h2 x p')
    (nw : p'.w ≠ 0) (irr : ¬ F.mem p.k)
    (line : p.w*p.k=p'.w*p'.k) :
    p.A=p'.A ∧ p.N=p'.N ∧ p.k=p'.k ∧ p.z=p'.z ∧ p.H*p.H=p'.H*p'.H := by
  have c := u.constant hh
  have c' := v.constant hh
  obtain ⟨et,eb,ek⟩ := recoverNormalized C F _ _ _ _ _ _ _ _ _ n2 n3
    (divNZ u.na u.nc) (divNZ v.na v.nc)
    (C.div u.a c) (C.div (C.sub c C.one) c)
    (C.div v.a c') (C.div (C.sub c' C.one) c') indep embedding hx
    u.w v.w nw irr line u.normalized v.normalized
  obtain ⟨ec,ea⟩ := recoverAC _ _ _ _ u.nc v.nc et eb
  rw [← ea] at ec
  have en := recoverGlass _ _ _ _ u.nc u.nn v.nn ec
  have ez : p.z=p'.z := by
    have a := u.kick
    have b := v.kick
    rw [← ek] at b
    grind only
  have i := u.index
  have j := v.index
  rw [← ea,← en] at j
  have r : 1+p.A*h2 ≠ 0 := by
    intro bad
    rw [bad,Semiring.mul_zero] at i
    exact u.nn i.symm
  exact ⟨ea,en,ek,ez,eqOfMul r (by grind only)⟩

#print axioms terminalRecovery
#print axioms irrationalKick
end Wedge.TerminalQuadratic
