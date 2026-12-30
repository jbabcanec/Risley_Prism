import AngularStages
import RotorAlignment

/-! One phase identity at a single tick, before terminal angular alignment.
All equalities are in a field of germs. Equality of two numerical points
alone does not supply these hypotheses. The three rotor slices and the
upstream tower can use different subfields of the common ambient field. -/

namespace Wedge.Ordered
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals Wedge.Angular
open Wedge.Spatial Wedge.StageRecovery Wedge.TerminalQuadratic

variable {K : Type} [Field K]

/-- Equal recovered quantities, in physical order. Squared indices are
expressed directly as H² + q·q. Recovered includes the input point,
actual face, internal slope, gap or screen distance, exit height and
propagated position. -/
structure OrderedOptics (a₁ a₂ a₃ b₁ b₂ b₃ : Stage K) : Prop where
  first : Recovered a₁ b₁
  second : Recovered a₂ b₂
  third : Recovered a₃ b₃
  index₁ : indexSq a₁ = indexSq b₁
  index₂ : indexSq a₂ = indexSq b₂
  index₃ : indexSq a₃ = indexSq b₃

/-- Frozen entrance points and distances on an individual rotor slice.
The two scanners' constants need not be equal. -/
structure Frozen (C : Base K) (a b : Stage K) : Prop where
  p : C.vec a.p
  p' : C.vec b.p
  d : C.mem a.d
  d' : C.mem b.d

theorem Frozen.moving {C : Base K} {a b : Stage K} {s : K} {e : K × K}
    (z : Frozen C a b) (ra : C.vec a.r) (rb : C.vec b.r)
    (face : a.u = scale s e) (cs : C.mem s) (ns : s ≠ 0)
    (ind : RotorIndependent C e) : Nonempty (MovingLine a b) :=
  movingFromRotor C s e (C.advance_mem z.p (C.add C.three z.d) ra)
    (C.advance_mem z.p' (C.add C.three z.d') rb) ra cs ns face ind

/-- Data on either of the two earlier aligned axes. A rational phase
field and an irrational exit radical are needed only on the true side. -/
structure Upstream (C F : Base K) (a b : Stage K) : Prop where
  slice : RotorSlice a b C F
  fixed : Frozen C a b
  rotor : ∃ (s : K) (e : K × K), a.u = scale s e ∧ C.mem s ∧ s ≠ 0 ∧ RotorIndependent C e

theorem Upstream.moving {C F : Base K} {a b : Stage K} (r : Upstream C F a b) :
    Nonempty (MovingLine a b) := by
  obtain ⟨s,e,u,cs,ns,ind⟩ := r.rotor
  exact r.fixed.moving
    (C.inside_mem r.slice.frozenA r.slice.glassA r.slice.va.hH)
    (C.inside_mem r.slice.frozenB r.slice.glassB r.slice.vb.hH)
    u cs ns ind

private theorem scaledMem {C : Base K} {x : K × K} {s : K}
    (cs : C.mem s) (cx : C.vec x) : C.vec (scale s x) :=
  ⟨C.mul cs cx.1, C.mul cs cx.2⟩

private theorem lineData {C F : Base K} {a : Stage K} {h e : K × K} {s N E : K}
    (v : Aligned C F h e a s N E) (embed : ∀ y, C.mem y → F.mem y)
    (ch : C.vec h) (fe : F.vec e) :
    C.vec a.r ∧ F.vec a.c ∧ F.vec a.w ∧ F.mem a.B := by
  have cr : C.vec a.r := by rw [v.slope]; exact scaledMem v.constS ch
  have r : F.vec a.r := ⟨embed _ cr.1,embed _ cr.2⟩
  have u : F.vec a.u := by rw [v.face]; exact scaledMem (embed _ v.constS) fe
  have c : F.vec a.c := F.advance_mem v.entrance (F.add F.three v.distance) r
  exact ⟨cr,c,⟨F.add r.1 u.1,F.add r.2 u.2⟩,F.div
    (F.sub v.distance (F.dot_mem u c)) (F.sub F.one (F.dot_mem u r)) v.valid.hden⟩

private theorem axialOutside {C F : Base K} {a : Stage K} {h e : K × K} {s N E : K}
    (v : Aligned C F h e a s N E) (embed : ∀ y, C.mem y → F.mem y)
    (ch : C.vec h) (fe : F.vec e) (irr : ¬ F.mem E) : ¬ F.mem a.Z := by
  have eq : a.q = scale a.H a.r := by
    have inv := Field.mul_inv_cancel v.valid.hH
    apply Prod.ext <;> simp only [Stage.r, inside, scale, Field.div_eq_mul_inv] <;> grind only
  have r : F.vec a.r := by
    rw [v.slope]
    exact scaledMem (embed _ v.constS) ⟨embed _ ch.1,embed _ ch.2⟩
  have q : F.vec a.q := by rw [eq]; exact scaledMem v.axial r
  have u : F.vec a.u := by rw [v.face]; exact scaledMem (embed _ v.constS) fe
  have elim : a.P - a.D*(a.H-a.Z) = E := by
    have div : (a.P-E)/a.D*a.D=a.P-E := Field.div_mul_cancel v.nd
    rw [v.roots.axial]
    grind only
  have slice : ExitSlice a F := ⟨q,u,v.axial,by rw [elim]; exact irr⟩
  exact slice.axial

variable {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {C₁ F₁ C₂ F₂ C₃ F₃ U V : Base K}

/-- The one-tick list of optical quantities used by the subsequent
generic-fiber argument. It has no clock or speed information on its own. -/
theorem OrderedOptics.readout (o : OrderedOptics a₁ a₂ a₃ b₁ b₂ b₃) :
    a₁.u = b₁.u ∧ a₂.u = b₂.u ∧ a₃.u = b₃.u ∧
    indexSq a₁ = indexSq b₁ ∧ indexSq a₂ = indexSq b₂ ∧ indexSq a₃ = indexSq b₃ ∧
    a₁.d = b₁.d ∧ a₃.d = b₃.d ∧ a₁.p = b₁.p ∧ a₁.r = b₁.r :=
  ⟨o.first.face,o.second.face,o.third.face,o.index₁,o.index₂,o.index₃,
   o.first.length,o.third.length,o.first.point,o.first.ray⟩

#print axioms OrderedOptics.readout

end Wedge.Ordered

/-! Terminal phases, directions and frequencies may differ.
lean and RotorAlignment.lean. -/

namespace Wedge.Ordered
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals Wedge.Angular
open Wedge.Spatial Wedge.StageRecovery Wedge.TerminalQuadratic Wedge.RotorAlignment

variable {K : Type} [Field K]

/-- Before angular alignment the terminal scanners have separate
normalized incident slopes h and g and modes m and n. The second
rotating direction has a constant phase offset d. -/
structure HarmonicData (C F : Base K) (a b : Stage K) (R : Harmonics C)
    (m n : Int) (h g d : K × K) (s t N M E G : K) : Prop where
  embed : ∀ x, C.mem x → F.mem x
  fixed : Frozen C a b
  hm : m ≠ 0
  hn : n ≠ 0
  ch : C.vec h
  cg : C.vec g
  cd : C.vec d
  unit : dot d d = 1
  nh : h.1 ≠ 0 ∨ h.2 ≠ 0
  ng : g.1 ≠ 0 ∨ g.2 ≠ 0
  generic : dot h h ≠ 1
  fe : F.vec (R.f m)
  fe' : F.vec (rot d (R.f n))
  normH : dot h h ≠ 0
  left : Aligned C F h (R.f m) a s N E
  right : Aligned C F g (rot d (R.f n)) b t M G
  flight : a.B ≠ 0
  flight' : b.B ≠ 0
  irr : ¬ F.mem E

variable {C F : Base K} {a b : Stage K} {R : Harmonics C} {m n : Int}
    {h g d : K × K} {s t N M E G : K}

private theorem competingDirection (z : HarmonicData C F a b R m n h g d s t N M E G) :
    b.w.1 ≠ 0 := by
  intro wy
  have hx : g.1 + d.1 * (R.f n).1 + (0-d.2)*(R.f n).2 = 0 := by
    have prod : t*(g.1 + d.1 * (R.f n).1 + (0-d.2)*(R.f n).2) = 0 := by
      simp only [Stage.w,direction,z.right.slope,z.right.face,rot,scale] at wy
      grind only
    exact (Field.of_mul_eq_zero prod).resolve_left z.right.ns
  have coord := rotorIndependent R n z.hn z.cg.1 z.cd.1 (C.sub C.zero z.cd.2) hx
  have hd := z.unit
  unfold dot at hd
  exact Field.zero_ne_one (α := K) (by grind only)

/-- An identity of terminal spots as germs forces parallel lines,
equal centers, matching terminal frequency and optical angular data.
Neither parallelism nor the phase shift is fixed in advance. -/
theorem identifiedTerminal (z : HarmonicData C F a b R m n h g d s t N M E G)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0) (screen : a.y = b.y) :
    m = n ∧ N = M ∧ Nonempty (MovingLine a b) ∧ Match a b ((t*d.1)/s) ∧
    ∃ τ : K, τ*τ = 1 ∧ b.q = scale τ a.q := by
  obtain ⟨ra,ca,wa,ba⟩ := lineData z.left z.embed z.ch z.fe
  obtain ⟨rb,cb,wb,_⟩ := lineData z.right z.embed z.cg z.fe'
  obtain ⟨mov⟩ := z.fixed.moving ra rb z.left.face z.left.constS z.left.ns
    (rotorIndependent R m z.hm)
  have nz := axialOutside z.left z.embed z.ch z.fe z.irr
  obtain ⟨par,hc⟩ := commonCenterFromExit z.left.valid z.right.valid mov
    ca cb wa wb (.inl (competingDirection z)) z.left.axial ba z.flight nz screen
  obtain ⟨mn,ne,_,mat,sign⟩ := opticalRecovery R m n z.hm z.hn z.ch z.cg z.cd z.unit
    z.nh z.ng z.generic n2 n3 z.embed z.fe (cubicFree R m z.hm z.ch z.normH n2) z.left z.right z.flight' z.irr hc screen par
  exact ⟨mn,ne,⟨mov⟩,mat,sign⟩

/-- Ordered one-tick optical recovery from an identity of phase germs
on recognized axes, with the two terminal modes still unknown. -/
theorem recoverHarmonic
    {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {C₁ F₁ C₂ F₂ U V : Base K}
    (A : Stack a₁ a₂ a₃) (B : Stack b₁ b₂ b₃)
    (first : Upstream C₁ F₁ a₁ b₁) (second : Upstream C₂ F₂ a₂ b₂)
    (last : HarmonicData C F a₃ b₃ R m n h g d s t N M E G)
    (tower : SpatialData U V a₁ a₂ a₃ b₁ b₂)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0) (screen : a₃.y = b₃.y) :
    m = n ∧ OrderedOptics a₁ a₂ a₃ b₁ b₂ b₃ := by
  obtain ⟨mn,ne,⟨v₃⟩,m₃,τ,ht,he⟩ := identifiedTerminal last n2 n3 screen
  obtain ⟨_,_,r₁,r₂⟩ := firstTwo A B first.slice second.slice ht he
  obtain ⟨v₁⟩ := first.moving
  obtain ⟨v₂⟩ := second.moving
  obtain ⟨_,_,_,o₁,o₂,o₃⟩ := signRemovalFromTower tower A B
    r₁.matchStage r₂.matchStage m₃ v₁ v₂ v₃ n3 screen
  have g₃ : indexSq a₃ = indexSq b₃ := by
    have gl := last.left.roots.glass
    have gr := last.right.roots.glass
    unfold indexSq
    grind only
  exact ⟨mn,o₁,o₂,o₃,r₁.glass.symm,r₂.glass.symm,g₃⟩

#print axioms identifiedTerminal
#print axioms recoverHarmonic

end Wedge.Ordered
