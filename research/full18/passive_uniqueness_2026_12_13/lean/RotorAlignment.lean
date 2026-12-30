import TerminalQuadratic
import SpatialRecovery

/-! From two actual propagated stages to the quadratic comparison.
A sign in the alignment of h and e is absorbed into
the second signed wedge slope before specifying the shared h and e. -/
namespace Wedge.StageRecovery
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals
open Wedge.Spatial Wedge.TerminalQuadratic

variable {K : Type} [Field K]

def scalars (F : Base K) : Scalars K where
  mem := F.mem
  one := F.one
  add := F.add
  sub := F.sub
  mul := F.mul
  div := by
    intro a b ha hb
    by_cases n : b = 0
    · rw [n, Field.div_zero]
      exact F.zero
    exact F.div ha hb n

private theorem cancelL {a b : K} (n : a ≠ 0) (h : a*b=0) : b=0 :=
  (Field.of_mul_eq_zero h).resolve_left n

/-- Use s B as the scalar coefficient of k along the common h+e. -/
def prism (a : Stage K) (s N : K) : Prism K where
  A := s*s
  N := N
  H := a.H
  z := a.Z/a.H
  k := a.H/a.Z-1
  w := s*a.B

/-- The frozen scanner, an aligned rotor and the two Snell roots.
N = n². The nonzero guards exclude flat, axial or index-degenerate
configurations when required by the divisions. -/
structure Aligned (C F : Base K) (h e : K × K) (a : Stage K) (s N E : K) : Prop where
  valid : a.Valid
  roots : SnellRoots a N E
  slope : a.r = scale s h
  face : a.u = scale s e
  constS : C.mem s
  constN : C.mem N
  entrance : F.vec a.p
  distance : F.mem a.d
  axial : F.mem a.H
  ns : s ≠ 0
  nn : N ≠ 0
  nd : a.D ≠ 0
  nc : kickC (s*s) (dot h h) N ≠ 0

variable {C F : Base K} {h e : K × K} {a b : Stage K} {s t N M E G : K}

private theorem qeq (v : Aligned C F h e a s N E) : a.q = scale a.H (scale s h) := by
  rw [← v.slope]
  apply Prod.ext
  · change a.q.1 = a.H * (a.q.1/a.H)
    rw [CommSemiring.mul_comm,Field.div_mul_cancel v.valid.hH]
  · change a.q.2 = a.H * (a.q.2/a.H)
    rw [CommSemiring.mul_comm,Field.div_mul_cancel v.valid.hH]

private theorem indexEq (v : Aligned C F h e a s N E) :
    a.H*a.H*(1+s*s*dot h h) = N := by
  have g := v.roots.glass
  rw [qeq v] at g
  simp only [dot,scale] at g ⊢
  grind only

private theorem dEq (v : Aligned C F h e a s N E) (norm : dot e e = 1) :
    a.D=1+s*s := by
  simp only [Stage.D, v.face, dot,scale] at norm ⊢
  grind only

private theorem pEq (v : Aligned C F h e a s N E) :
    a.P=a.H*(1-s*s*dot e h) := by
  rw [Stage.P, qeq v,v.face]
  simp only [dot,scale]
  grind only

private theorem radicalLinear (v : Aligned C F h e a s N E) :
    E = a.P - a.D*(a.H-a.Z) := by
  have d : (a.P-E)/a.D*a.D=a.P-E := Field.div_mul_cancel v.nd
  rw [v.roots.axial]
  grind only

private theorem axialPolynomial (v : Aligned C F h e a s N E) :
    a.D*(a.H-a.Z)*(a.H-a.Z)-2*a.P*(a.H-a.Z)+N-1=0 := by
  have r := v.roots.exitRoot
  rw [radicalLinear v] at r
  apply cancelL v.nd
  grind only

private theorem axialUnitEq (v : Aligned C F h e a s N E) (norm : dot e e = 1) :
    let z := a.Z/a.H
    a.H*a.H*(s*s*dot h h+2*(s*s)*dot e h*(1-z)+s*s*(1-z)*(1-z)+z*z)=1 := by
  have p := axialPolynomial v
  rw [dEq v norm,pEq v,← indexEq v] at p
  have d : a.Z/a.H*a.H=a.Z := Field.div_mul_cancel v.valid.hH
  grind only

private theorem scaledVec (F : Base K) {x : K × K} {l : K} (hl : F.mem l)
    (hx : F.vec x) : F.vec (scale l x) := ⟨F.mul hl hx.1,F.mul hl hx.2⟩

private theorem translated (v : Aligned C F h e a s N E)
    (embed : ∀ y, C.mem y → F.mem y)
    (fh : F.vec h) (fe : F.vec e) (norm : dot e e = 1) :
    Valid (scalars C) (scalars F) (dot h h) (dot e h) (prism a s N) := by
  have fs := embed _ v.constS
  have r : F.vec a.r := by rw [v.slope]; exact scaledVec F fs fh
  have u : F.vec a.u := by rw [v.face]; exact scaledVec F fs fe
  have c : F.vec a.c := F.advance_mem v.entrance (F.add F.three v.distance) r
  have flightMem : F.mem a.B :=
    F.div (F.sub v.distance (F.dot_mem u c)) (F.sub F.one (F.dot_mem u r)) v.valid.hden
  refine ⟨C.mul v.constS v.constS, v.constN, F.mul fs flightMem,
    fun eq => v.ns (cancelL v.ns eq), v.nn, v.valid.hH, v.nc,
    indexEq v, ?_, axialUnitEq v norm⟩
  change a.Z/a.H*(1+(a.H/a.Z-1))=1
  have d : a.Z/a.H*a.H=a.Z := Field.div_mul_cancel v.valid.hH
  have z : a.H/a.Z*a.Z=a.H := Field.div_mul_cancel v.valid.hZ
  have nh := v.valid.hH
  have hz : a.H*(a.Z/a.H*(1+(a.H/a.Z-1))-1)=0 := by grind only
  have diff := cancelL nh hz
  grind only

private theorem outsideBase (v : Aligned C F h e a s N E)
    (embed : ∀ y, C.mem y → F.mem y) (fh : F.vec h) (fe : F.vec e)
    (norm : dot e e = 1) (irr : ¬ F.mem E) : ¬ F.mem (a.H/a.Z-1) := by
  have eirr : ¬ F.mem (E/a.H) := by
    intro r
    have prod := F.mul r v.axial
    rw [Field.div_mul_cancel v.valid.hH] at prod
    exact irr prod
  have ak := (translated v embed fh fe norm).kick
  have fs := embed _ v.constS
  apply irrationalKick (scalars F) (s*s) (dot e h) (a.Z/a.H) _ (E/a.H)
    (F.mul fs fs) (F.dot_mem fe fh) ak _ eirr
  have rel := radicalLinear v
  rw [dEq v norm,pEq v] at rel
  have d : a.Z/a.H*a.H=a.Z := Field.div_mul_cancel v.valid.hH
  have e' : E/a.H*a.H=E := Field.div_mul_cancel v.valid.hH
  have diff : a.H*(E/a.H-((1+s*s)*(a.Z/a.H)-s*s*(1+dot e h)))=0 := by grind only
  have eq := cancelL v.valid.hH diff
  grind only

private theorem asLine (v : Aligned C F h e a s N E) :
    a.y = advance a.c ((prism a s N).w * (prism a s N).k) (direction h e) := by
  have eq : a.y = advance a.c (a.B * (a.H/a.Z-1)) a.w :=
    terminal_position a.p a.q a.u a.H a.Z a.d a.zeta
      v.valid.hH v.valid.hZ v.valid.hit v.valid.hden
  rw [eq,Stage.w,v.slope,v.face]
  simp only [advance,prism,scale,direction,Prod.mk.injEq]
  grind only

private theorem sameLine (v : Aligned C F h e a s N E)
    (v' : Aligned C F h e b t M G) (nw : h.1+e.1 ≠ 0 ∨ h.2+e.2 ≠ 0)
    (centerEq : a.c=b.c) (same : a.y=b.y) :
    (prism a s N).w*(prism a s N).k=(prism b t M).w*(prism b t M).k := by
  rw [asLine v,asLine v',centerEq] at same
  simp only [advance,direction,Prod.mk.injEq] at same
  have diff : (prism a s N).w*(prism a s N).k-(prism b t M).w*(prism b t M).k = 0 := by
    cases nw with
    | inl g => apply cancelL g; grind only
    | inr g => apply cancelL g; grind only
  grind only

private theorem sameScale {r u : K} {y : K × K} (hr : r ≠ 0) :
    scale u y = scale (u/r) (scale r y) := by
  have eq : u/r*r=u := Field.div_mul_cancel hr
  simp only [scale,Prod.mk.injEq]
  grind only

private theorem signRatio {x y : K} (nx : x ≠ 0) (eq : x*x=y*y) :
    y/x*(y/x)=1 := by
  have div : y/x*x=y := Field.div_mul_cancel nx
  have z : x*(x*(y/x*(y/x)-1))=0 := by grind only
  have d := cancelL nx (cancelL nx z)
  grind only

/-- After (4), the two terminal stages have identical squared indices
and signed slopes in the same normalized direction. They satisfy Match,
and their incoming transverse momenta differ by a sign, the input to §5.
The first radical alone must lie outside F. -/
theorem recoverStage (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (embed : ∀ y, C.mem y → F.mem y)
    (ch : C.vec h) (fe : F.vec e) (norm : dot e e = 1)
    (indep : CubicFree (scalars C) (dot e h))
    (v : Aligned C F h e a s N E) (v' : Aligned C F h e b t M G)
    (nw : h.1+e.1 ≠ 0 ∨ h.2+e.2 ≠ 0) (nb : b.B ≠ 0)
    (irr : ¬ F.mem E) (centerEq : a.c=b.c) (same : a.y=b.y) :
    N=M ∧ s*s=t*t ∧ Match a b (t/s) ∧
    ∃ τ : K, τ*τ=1 ∧ b.q=scale τ a.q := by
  have fh : F.vec h := ⟨embed _ ch.1,embed _ ch.2⟩
  have ia := outsideBase v embed fh fe norm irr
  have nz : (prism b t M).w ≠ 0 := fun h => nb (cancelL v'.ns h)
  obtain ⟨ea,en,ek,_,eh⟩ := terminalRecovery (scalars C) (scalars F)
    (dot h h) (dot e h) (prism a s N) (prism b t M)
    n2 n3 embed (C.dot_mem ch ch) (F.dot_mem fe fh) indep
    (translated v embed fh fe norm) (translated v' embed fh fe norm)
    nz ia (sameLine v v' nw centerEq same)
  change s*s=t*t at ea
  change a.H/a.Z-1=b.H/b.Z-1 at ek
  change a.H*a.H=b.H*b.H at eh
  have hs := signRatio v.ns ea
  have hd := signRatio v.valid.hH eh
  have nk : a.H/a.Z-1 ≠ 0 := by
    intro h
    exact ia (by rw [h]; exact F.zero)
  refine ⟨en,ea,⟨v.valid,v'.valid,hs,?_,?_,by grind only,nk⟩, (t/s)*(b.H/a.H),?_,?_⟩
  · rw [v'.slope,v.slope]
    exact sameScale v.ns
  · rw [v'.face,v.face]
    exact sameScale v.ns
  · grind only
  · rw [qeq v',qeq v]
    have e1 : t/s*s=t := Field.div_mul_cancel v.ns
    have e2 : b.H/a.H*a.H=b.H := Field.div_mul_cancel v.valid.hH
    simp only [scale,Prod.mk.injEq]
    grind only

#print axioms recoverStage
end Wedge.StageRecovery

/-! Angular alignment from the sparse harmonic identity on a common
integer power cover. lean. -/
namespace Wedge.RotorAlignment
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals
open Wedge.Spatial Wedge.StageRecovery Wedge.TerminalQuadratic
variable {K : Type} [Field K]

def rot (d e : K × K) : K × K :=
  (d.1*e.1-d.2*e.2,d.2*e.1+d.1*e.2)

/-- An integer frequency occurs alone up to reflection. -/
def Isolated (i j k : Int) : Prop :=
  i ≠ 0 ∧ i ≠ j ∧ i ≠ -j ∧ i ≠ k ∧ i ≠ -k

/-- f m represents (cos(ms),sin(ms)). The sparse independence input
asserts only that the coefficient pair at an isolated nonzero frequency
of a constant-plus-three-mode identity vanishes. The other two modes may
coincide with each other or with the zero mode. -/
structure Harmonics (C : Base K) where
  f : Int → K × K
  origin : f 0 = (1,0)
  cosDiff : ∀ i j, dot (f i) (f j) = (f (j-i)).1
  sinDiff : ∀ i j, det (f i) (f j) = (f (j-i)).2
  sparse : ∀ i j k : Int, Isolated i j k →
    ∀ (a b c : K × K) (d : K), C.vec a → C.vec b → C.vec c → C.mem d →
      dot a (f i) + dot b (f j) + dot c (f k) + d = 0 → a = (0,0)

variable {C F : Base K} {h g d : K × K}

theorem Harmonics.norm (H : Harmonics C) (i : Int) : dot (H.f i) (H.f i) = 1 := by
  rw [H.cosDiff,Int.sub_self,H.origin]

private theorem frequency (m n : Int) (hm : m ≠ 0) (hn : n ≠ 0) (ne : m ≠ n) :
    Isolated m n (n-m) ∨ Isolated n m (n-m) ∨ Isolated (n-m) m n := by
  unfold Isolated
  omega

/-- Algebraic expansion of [h+e_m, g+R_d e_n]. -/
private theorem modes (H : Harmonics C) (m n : Int)
    (eq : det (direction h (H.f m)) (direction g (rot d (H.f n))) = 0) :
    dot (g.2,0-g.1) (H.f m) +
    dot (det h d,dot h d) (H.f n) +
    dot (d.2,d.1) (H.f (n-m)) + det h g = 0 := by
  have co := H.cosDiff m n
  have si := H.sinDiff m n
  simp only [dot, det, direction, rot] at co si eq ⊢
  grind only

private theorem forceFreq (H : Harmonics C) (m n : Int) (hm : m ≠ 0) (hn : n ≠ 0)
    (ch : C.vec h) (cg : C.vec g) (cd : C.vec d) (unit : dot d d = 1)
    (nh : h.1 ≠ 0 ∨ h.2 ≠ 0) (ng : g.1 ≠ 0 ∨ g.2 ≠ 0)
    (eq : det (direction h (H.f m)) (direction g (rot d (H.f n))) = 0) : m=n := by
  have a : C.vec (g.2,0-g.1) := ⟨cg.2,C.sub C.zero cg.1⟩
  have b : C.vec (det h d,dot h d) := ⟨C.det_mem ch cd,C.dot_mem ch cd⟩
  have c : C.vec (d.2,d.1) := ⟨cd.2,cd.1⟩
  have q := C.det_mem ch cg
  have id := modes H m n eq
  by_cases same : m=n
  · exact same
  rcases frequency m n hm hn same with i|j|k
  · have z := H.sparse _ _ _ i _ _ _ _ a b c q id
    simp only [Prod.mk.injEq] at z
    grind only
  · have z := H.sparse _ _ _ j _ _ _ _ b a c q (by grind only)
    simp only [Prod.mk.injEq,dot,det] at z unit
    grind only
  · have z := H.sparse _ _ _ k _ _ _ _ c a b q (by grind only)
    simp only [Prod.mk.injEq,dot] at z unit
    exfalso
    apply Field.zero_ne_one (α := K)
    grind only

/-- For equal nonzero frequencies, extract the two first-harmonic
coefficients and the constant. The exceptional circle h²=1 is explicit. -/
private theorem commonMode (H : Harmonics C) (m : Int) (hm : m ≠ 0)
    (ch : C.vec h) (cg : C.vec g) (cd : C.vec d) (unit : dot d d = 1)
    (generic : dot h h ≠ 1)
    (eq : det (direction h (H.f m)) (direction g (rot d (H.f m))) = 0) :
    d.1*d.1=1 ∧ d.2=0 ∧ g=scale d.1 h := by
  have a : C.vec (g.2 + det h d,dot h d-g.1) :=
    ⟨C.add cg.2 (C.det_mem ch cd),C.sub (C.dot_mem ch cd) cg.1⟩
  have z : C.vec (0,0) := ⟨C.zero,C.zero⟩
  have id := modes H m m eq
  rw [Int.sub_self,H.origin] at id
  have i : Isolated m 0 0 := by unfold Isolated; omega
  have first := H.sparse _ _ _ i _ _ _ _ a z z (C.add cd.2 (C.det_mem ch cg))
    (by simp only [dot] at id ⊢; grind only)
  simp only [Prod.mk.injEq,det,dot] at first generic id unit
  have pr : (h.1*h.1+h.2*h.2-1)*d.2 = 0 := by grind only
  have sine := (Field.of_mul_eq_zero pr).resolve_left (by grind only)
  simp only [scale,Prod.ext_iff]
  grind only

/-- Aligned directions up to the same sign. -/
theorem align (H : Harmonics C) (m n : Int) (hm : m ≠ 0) (hn : n ≠ 0)
    (ch : C.vec h) (cg : C.vec g) (cd : C.vec d) (unit : dot d d = 1)
    (nh : h.1 ≠ 0 ∨ h.2 ≠ 0) (ng : g.1 ≠ 0 ∨ g.2 ≠ 0)
    (generic : dot h h ≠ 1)
    (eq : det (direction h (H.f m)) (direction g (rot d (H.f n))) = 0) :
    m=n ∧ d.1*d.1=1 ∧ g=scale d.1 h ∧ rot d (H.f n)=scale d.1 (H.f m) := by
  have mn := forceFreq H m n hm hn ch cg cd unit nh ng eq
  subst n
  obtain ⟨sign,z,gh⟩ := commonMode H m hm ch cg cd unit generic eq
  refine ⟨rfl,sign,gh,?_⟩
  simp only [rot,scale,z,Prod.mk.injEq]
  grind only

variable {a b : Stage K} {s t N M E G : K}

private theorem scaledDirection {e : K × K} (v : Aligned C F h e a s N E) :
    a.w=scale s (direction h e) := by
  simp only [Stage.w,v.slope,v.face,scale,direction,Prod.mk.injEq]
  grind only

private theorem absorb {e e' : K × K} {l : K}
    (v : Aligned C F g e' b t M G) (sign : l*l=1) (cl : C.mem l)
    (gh : g=scale l h) (ee : e'=scale l e) : Aligned C F h e b (t*l) M G := by
  have nz : l ≠ 0 := by
    intro z
    rw [z,Semiring.zero_mul] at sign
    exact Field.zero_ne_one sign
  have mag : dot g g=dot h h := by
    simp only [gh,scale,dot]
    grind only
  have mag' : t*l*(t*l)=t*t := by grind only
  refine ⟨v.valid,v.roots,?_,?_,C.mul v.constS cl,v.constN,
    v.entrance,v.distance,v.axial,?_,v.nn,v.nd,?_⟩
  · simp only [v.slope,gh,scale,Prod.mk.injEq]
    grind only
  · simp only [v.face,ee,scale,Prod.mk.injEq]
    grind only
  · intro z
    exact nz ((Field.of_mul_eq_zero z).resolve_left v.ns)
  · rw [mag',← mag]
    exact v.nc

/-- Combine sparse harmonic alignment with the actual Snell unit
equation and the line coordinate. The direction determinant and center
are the consequences of two rational lines sharing an irrational spot. -/
theorem opticalRecovery (H : Harmonics C) (m n : Int) (hm : m ≠ 0) (hn : n ≠ 0)
    (ch : C.vec h) (cg : C.vec g) (cd : C.vec d) (unit : dot d d = 1)
    (nh : h.1 ≠ 0 ∨ h.2 ≠ 0) (ng : g.1 ≠ 0 ∨ g.2 ≠ 0)
    (generic : dot h h ≠ 1)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (embed : ∀ y, C.mem y → F.mem y) (fe : F.vec (H.f m))
    (indep : CubicFree (scalars C) (dot (H.f m) h))
    (v : Aligned C F h (H.f m) a s N E) (v' : Aligned C F g (rot d (H.f n)) b t M G)
    (nb : b.B ≠ 0) (irr : ¬ F.mem E)
    (centerEq : a.c=b.c) (same : a.y=b.y) (parallel : det a.w b.w=0) :
    m=n ∧ N=M ∧ s*s=t*t ∧ Match a b ((t*d.1)/s) ∧
    ∃ τ : K, τ*τ=1 ∧ b.q=scale τ a.q := by
  rw [scaledDirection v,scaledDirection v'] at parallel
  have detEq : det (direction h (H.f m)) (direction g (rot d (H.f n))) = 0 := by
    have prod : s*(t*(det (direction h (H.f m)) (direction g (rot d (H.f n)))))=0 := by
      simp only [scale,det] at parallel ⊢
      grind only
    exact (Field.of_mul_eq_zero ((Field.of_mul_eq_zero prod).resolve_left v.ns)).resolve_left v'.ns
  obtain ⟨mn,ss,gh,ee⟩ := align H m n hm hn ch cg cd unit nh ng generic detEq
  have w : h.1+(H.f m).1 ≠ 0 ∨ h.2+(H.f m).2 ≠ 0 := by
    have norm := H.norm m
    simp only [dot] at norm generic
    grind only
  have b' := absorb v' ss cd.1 gh ee
  obtain ⟨en,es,mat,q⟩ := recoverStage n2 n3 embed ch fe (H.norm m) indep v b' w nb irr centerEq same
  exact ⟨mn,en,by grind only,mat,q⟩

#print axioms align
#print axioms opticalRecovery
end Wedge.RotorAlignment

/-! From sparse coefficients to all the independence inputs in §4.
-/
namespace Wedge.RotorAlignment
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals
open Wedge.Spatial Wedge.StageRecovery Wedge.TerminalQuadratic
variable {K : Type} [Field K] {C F : Base K} {h g d : K × K}

private theorem plus (H : Harmonics C) (i j : Int) :
    H.f (i+j)=rot (H.f i) (H.f j) := by
  have a := H.cosDiff i (i+j)
  have b := H.sinDiff i (i+j)
  have n := H.norm i
  rw [show i+j-i=j by omega] at a b
  simp only [Prod.ext_iff,dot,det,rot] at a b n ⊢
  grind only

private theorem rotMem (a b : K × K) (ca : C.vec a) (cb : C.vec b) : C.vec (rot a b) :=
  ⟨C.sub (C.mul ca.1 cb.1) (C.mul ca.2 cb.2),C.add (C.mul ca.2 cb.1) (C.mul ca.1 cb.2)⟩

private theorem scaleMem {a : K} {b : K × K} (ca : C.mem a) (cb : C.vec b) :
    C.vec (scale a b) := ⟨C.mul ca cb.1,C.mul ca cb.2⟩

private theorem scaleDot (a : K) (b c : K × K) : dot (scale a b) c = a*dot c b := by
  simp only [dot,scale]
  grind only

private theorem rotNZ {a b : K × K} (na : dot a a ≠ 0) (nb : dot b b ≠ 0) :
    dot (rot a b) (rot a b) ≠ 0 := by
  intro he
  have p : dot a a*dot b b=0 := by simp only [dot,rot] at he ⊢; grind only
  exact na ((Field.of_mul_eq_zero p).resolve_right nb)

private theorem scaleZero {a : K} {b : K × K} (nb : dot b b ≠ 0)
    (h : scale a b=(0,0)) : a=0 := by
  have p := scaleDot a b b
  rw [h] at p
  have z : a*dot b b=0 := by unfold dot at p ⊢; grind only
  exact (Field.of_mul_eq_zero z).resolve_right nb

private theorem double (H : Harmonics C) (m : Int) (h : K × K) :
    dot (H.f (2*m)) (rot h h) = 2*dot (H.f m) h * dot (H.f m) h-dot h h := by
  rw [show 2*m=m+m by omega, plus]
  have nm := H.norm m
  simp only [rot,dot] at nm ⊢
  grind only

private theorem triple (H : Harmonics C) (m : Int) (h : K × K) :
    let x := dot (H.f m) h
    dot (H.f (3*m)) (rot h (rot h h)) = 4*x*x*x-3*dot h h*x := by
  rw [show 3*m=m+(m+m) by omega, plus, plus]
  have nm := H.norm m
  simp only [rot,dot] at nm ⊢
  grind only

theorem cubicFree (H : Harmonics C) (m : Int) (hm : m ≠ 0)
    (ch : C.vec h) (nh : dot h h ≠ 0) (n2 : (2:K) ≠ 0) :
    CubicFree (scalars C) (dot (H.f m) h) := by
  intro a b c d ca cb cc cd eq
  have h2 := rotMem h h ch ch
  have h3 := rotMem h _ ch h2
  have two : C.mem 2 := (scalars C).two
  have four : C.mem 4 := by rw [show (4:K)=2*2 by grind only]; exact C.mul two two
  have r := C.dot_mem ch ch
  have u := scaleMem ca h3
  have v := scaleMem (C.mul two cb) h2
  have w := scaleMem (C.add (C.mul four cc) (C.mul (C.mul C.three ca) r)) ch
  have y := C.add (C.mul four cd) (C.mul (C.mul two cb) r)
  have rel : dot (scale a (rot h (rot h h))) (H.f (3*m)) +
      dot (scale (2*b) (rot h h)) (H.f (2*m)) +
      dot (scale (4*c+3*a*dot h h) h) (H.f m) + (4*d+2*b*dot h h) = 0 := by
    rw [scaleDot,scaleDot,scaleDot,triple,double]
    grind only
  have nz := rotNZ nh nh
  have za := scaleZero (rotNZ nh nz)
    (H.sparse (3*m) (2*m) m (by unfold Isolated; omega) _ _ _ _ u v w y rel)
  have zb := scaleZero nz
    (H.sparse (2*m) (3*m) m (by unfold Isolated; omega) _ _ _ _ v u w y (by grind only))
  have zc := scaleZero nh
    (H.sparse m (3*m) (2*m) (by unfold Isolated; omega) _ _ _ _ w u v y (by grind only))
  have eb := (Field.of_mul_eq_zero zb).resolve_left n2
  have ec : 2*(2*c)=0 := by grind only
  have g := (Field.of_mul_eq_zero ((Field.of_mul_eq_zero ec).resolve_left n2)).resolve_left n2
  exact ⟨za,eb,g,by grind only⟩

theorem rotorIndependent (H : Harmonics C) (m : Int) (hm : m ≠ 0) :
    RotorIndependent C (H.f m) := by
  intro x y z cx cy cz eq
  have q : C.vec (0,0) := ⟨C.zero,C.zero⟩
  have r : C.vec (y,z) := ⟨cy,cz⟩
  have p := H.sparse m 0 0 (by unfold Isolated; omega) _ _ _ _ r q q cx
    (by simp only [dot]; grind only)
  simp only [Prod.mk.injEq] at p
  grind only

#print axioms cubicFree
#print axioms rotorIndependent
end Wedge.RotorAlignment
