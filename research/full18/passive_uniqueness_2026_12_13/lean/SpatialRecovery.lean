import RadicalTower

/-! Spatial sign removal for three successive stages.

A direct alternative to inverting the transfer matrix in §6. Two distinct
directions of the moving line recover its center. The position and
intersection identities then recover the signed distance. All equations
are over a field of germs. Variation and the two genuine upstream radical
actions are explicit hypotheses, never inferred from a single spot. -/

namespace Wedge.Spatial
open Lean.Grind Wedge.Terminal Wedge.LastAxis

variable {K : Type} [Field K]

def scale (s : K) (x : K × K) : K × K := (s*x.1,s*x.2)
def move (f : Action K) (x : K × K) : K × K := (f.act x.1, f.act x.2)

private theorem cancel {x y : K} (h : x ≠ 0) (e : x*y = 0) : y = 0 :=
  (Field.of_mul_eq_zero e).resolve_left h

private theorem scalar_cancel {x y z : K} (h : x ≠ 0) (e : x*y = x*z) : y = z := by
  have t : x*(y-z) = 0 := by grind only
  have := cancel h t
  grind only

private theorem vec_cancel {x : K × K} {y z : K}
    (nx : x.1 ≠ 0 ∨ x.2 ≠ 0) (e : scale y x = scale z x) : y = z := by
  simp only [scale, Prod.mk.injEq] at e
  cases nx with
  | inl h => exact scalar_cancel h (by grind only)
  | inr h => exact scalar_cancel h (by grind only)

/-- Angular conclusions used from §5 and guards on the true stage. -/
structure Match (a b : Stage K) (s : K) : Prop where
  va : a.Valid
  vb : b.Valid
  sign : s*s = 1
  slope : b.r = scale s a.r
  face : b.u = scale s a.u
  axial : b.H / b.Z = a.H / a.Z
  kick : a.H / a.Z - 1 ≠ 0

theorem Match.line {a b : Stage K} {s : K} (m : Match a b s) :
    b.w = scale s a.w := by
  simp only [Stage.w, direction, m.slope, m.face, scale, Prod.mk.injEq]
  grind only

theorem Match.projection {a b : Stage K} {s : K} (m : Match a b s) :
    dot b.u b.r = dot a.u a.r := by
  simp only [dot, m.face, m.slope, scale]
  have := m.sign
  grind only

/-- A change of the current rotor fixes both upstream centers and moves
the line in a transverse direction. This need only hold on one slice. -/
structure Variation (a b : Stage K) where
  f : Action K
  fixA : move f a.c = a.c
  fixB : move f b.c = b.c
  transverse : det a.w (move f a.w) ≠ 0

theorem Variation.nonzero {a b : Stage K} (v : Variation a b) :
    a.w.1 ≠ 0 ∨ a.w.2 ≠ 0 := by
  have := v.transverse
  unfold det at this
  grind only

private theorem two_lines (x y w v : K × K) (h : det w v ≠ 0)
    (u : det x w = det y w) (t : det x v = det y v) : x = y := by
  apply Prod.ext
  · apply scalar_cancel h
    unfold det at *
    grind only
  · apply scalar_cancel h
    unfold det at *
    grind only

private theorem det_move (f : Action K) (x y : K × K) :
    f.act (det x y) = det (move f x) (move f y) := by
  simp only [move, det, f.sub, f.mul]

/-- Two moving lines with a common point at each orientation intersect
at the same fixed center. -/
theorem centers {a b : Stage K} {s : K} (m : Match a b s)
    (v : Variation a b) (same : a.y = b.y) : a.c = b.c := by
  have ha := a.incident m.va
  have hb := b.incident m.vb
  rw [← same, m.line] at hb
  have line : det a.c a.w = det b.c a.w := by
    have ns : s ≠ 0 := by
      intro h
      apply Field.zero_ne_one (α := K)
      have := m.sign
      grind only
    apply scalar_cancel ns
    simp only [det, scale] at ha hb ⊢
    grind only
  have alt := congrArg v.f.act line
  rw [det_move, det_move, v.fixA, v.fixB] at alt
  exact two_lines _ _ _ _ v.transverse line alt

private theorem place (a : Stage K) (va : a.Valid) :
    a.y = advance a.c (a.B * (a.H/a.Z-1)) a.w :=
  terminal_position a.p a.q a.u a.H a.Z a.d a.zeta va.hH va.hZ va.hit va.hden

private theorem clear_flight (a : Stage K) (va : a.Valid) :
    a.B * (1 - dot a.u a.r) = a.d - dot a.u a.c := by
  change ((a.d - dot a.u a.c) / (1 - dot a.u a.r)) * (1 - dot a.u a.r) = _
  rw [Field.div_eq_mul_inv, Semiring.mul_assoc, Field.inv_mul_cancel va.hden,
    Semiring.mul_one]

private theorem affine_cancel (x w : K × K) (A B s : K)
    (nw : w.1 ≠ 0 ∨ w.2 ≠ 0)
    (e : advance x A w = advance x B (scale s w)) : A = s*B := by
  apply vec_cancel nw
  simp only [advance, scale, Prod.mk.injEq] at e ⊢
  grind only

/-- Recover the signed distance from the line coordinate and the actual
tilted-plane intersection equation. -/
theorem distance {a b : Stage K} {s : K} (m : Match a b s)
    (nw : a.w.1 ≠ 0 ∨ a.w.2 ≠ 0)
    (same : a.y = b.y) (centerEq : a.c = b.c) : a.d = s*b.d := by
  rw [place a m.va, place b m.vb, ← centerEq, m.line, m.axial] at same
  have h := affine_cancel _ _ _ _ _ nw same
  have fl : a.B = s*b.B := scalar_cancel m.kick (by grind only)
  have ha := clear_flight a m.va
  have hb := clear_flight b m.vb
  rw [m.projection, ← centerEq] at hb
  have du : dot b.u a.c = s*dot a.u a.c := by
    simp only [dot, m.face, scale]
    grind only
  rw [du] at hb
  have := m.sign
  grind only

/-- The entrance position difference after eliminating the distance.
This is the remaining constant term of equation (7). -/
theorem signed_stage {a b : Stage K} {s : K} (m : Match a b s)
    (v : Variation a b) (same : a.y = b.y) :
    a.d = s*b.d ∧ b.p = advance a.p (3*(1-s)) a.r := by
  have hc := centers m v same
  have hd := distance m v.nonzero same hc
  refine ⟨hd, ?_⟩
  simp only [Stage.c, center, advance, m.slope, scale, Prod.mk.injEq] at hc ⊢
  grind only

/-- An upstream radical conjugation fixes both entrance points and the
incoming momentum, changes the sign of H, and fixes the branch sign.
The scalar 3 is fixed because the action fixes 1. -/
structure Radical (a b : Stage K) (s : K) where
  f : Action K
  one : f.act 1 = 1
  sign : f.act s = s
  p : move f a.p = a.p
  p' : move f b.p = b.p
  axial : f.act a.H = -a.H
  incoming : move f a.q = a.q
  active : a.q.1 ≠ 0 ∨ a.q.2 ≠ 0

private theorem flip_coordinate (f : Action K) (x y r H q s : K)
    (one : f.act 1 = 1) (fs : f.act s = s)
    (fx : f.act x = x) (fy : f.act y = y)
    (fh : f.act H = -H) (fq : f.act q = q)
    (e : y = x + 3*(1-s)*r) (eq : r*H = q)
    (nq : q ≠ 0) (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0) : s = 1 := by
  have h : (y-x)*H = 3*(1-s)*q := by grind only
  have three : f.act 3 = 3 := by
    have t : (3:K) = 1+1+1 := by grind only
    rw [t, f.add, f.add, one]
  have hh := congrArg f.act h
  rw [f.mul, f.sub, fy, fx, fh, f.mul, f.mul, three, f.sub, one, fs, fq] at hh
  have hz : 2*(3*(q*(1-s))) = 0 := by grind only
  have := cancel nq (cancel n3 (cancel n2 hz))
  grind only

theorem radical_sign {a b : Stage K} {s : K} (va : a.Valid)
    (rad : Radical a b s) (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0)
    (eq : b.p = advance a.p (3*(1-s)) a.r) : s = 1 := by
  have hq := rad.incoming
  have hp := rad.p
  have hp' := rad.p'
  have hx : ∀ x : K, (x / a.H) * a.H = x := by
    intro x
    rw [Field.div_eq_mul_inv, Semiring.mul_assoc, Field.inv_mul_cancel va.hH,
      Semiring.mul_one]
  cases rad.active with
  | inl nx =>
    exact flip_coordinate rad.f a.p.1 b.p.1 a.r.1 a.H a.q.1 s rad.one rad.sign
      (congrArg Prod.fst hp) (congrArg Prod.fst hp') rad.axial (congrArg Prod.fst hq)
      (congrArg Prod.fst eq) (hx _) nx n2 n3
  | inr ny =>
    exact flip_coordinate rad.f a.p.2 b.p.2 a.r.2 a.H a.q.2 s rad.one rad.sign
      (congrArg Prod.snd hp) (congrArg Prod.snd hp') rad.axial (congrArg Prod.snd hq)
      (congrArg Prod.snd eq) (hx _) ny n2 n3

/-- Positional linkage, transverse momentum conservation and equal air
gaps for all three stages of one scanner. -/
structure Stack (a b c : Stage K) : Prop where
  point2 : b.p = a.y
  point3 : c.p = b.y
  air2 : b.q = advance a.q (a.H-a.Z) a.u
  air3 : c.q = advance b.q (b.H-b.Z) b.u
  spacing : a.d = b.d
  gap : a.d ≠ 0

/-- Geometric quantities in physical order. -/
structure Recovered (a b : Stage K) : Prop where
  point : a.p = b.p
  face : a.u = b.u
  ray : a.r = b.r
  length : a.d = b.d
  height : a.zeta = b.zeta
  out : a.y = b.y

private theorem solved {a b : Stage K} {s : K} (m : Match a b s)
    (same : a.y = b.y) (hd : a.d = s*b.d)
    (hp : b.p = advance a.p (3*(1-s)) a.r) (sign : s = 1) : Recovered a b := by
  have hr := m.slope
  have hu := m.face
  subst s
  simp only [scale, Semiring.one_mul] at hr hu hd
  have pr : a.p = b.p := by
    apply Prod.ext
    · have h := congrArg Prod.fst hp
      simp only [advance] at h
      grind only
    · have h := congrArg Prod.snd hp
      simp only [advance] at h
      grind only
  have ha := flight_eq a.p a.r a.u a.d a.zeta m.va.hit m.va.hden
  have hb := flight_eq b.p b.r b.u b.d b.zeta m.vb.hit m.vb.hden
  have ra : b.r = a.r := hr
  have ua : b.u = a.u := hu
  rw [← pr, ra, ua, ← hd] at hb
  exact ⟨pr, ua.symm, ra.symm, hd, by grind only, same⟩

/-- A separate H conjugation is needed only for stages 2 and 3.
At the first stage the already recovered common gap fixes the sign. -/
theorem signRemoval
    {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {s₁ s₂ s₃ : K}
    (A : Stack a₁ a₂ a₃) (B : Stack b₁ b₂ b₃)
    (m₁ : Match a₁ b₁ s₁) (m₂ : Match a₂ b₂ s₂) (m₃ : Match a₃ b₃ s₃)
    (v₁ : Variation a₁ b₁) (v₂ : Variation a₂ b₂) (v₃ : Variation a₃ b₃)
    (h₂ : Radical a₂ b₂ s₂) (h₃ : Radical a₃ b₃ s₃)
    (n2 : (2:K) ≠ 0) (n3 : (3:K) ≠ 0) (screen : a₃.y = b₃.y) :
    s₁ = 1 ∧ s₂ = 1 ∧ s₃ = 1 ∧
    Recovered a₁ b₁ ∧ Recovered a₂ b₂ ∧ Recovered a₃ b₃ := by
  obtain ⟨d₃,p₃⟩ := signed_stage m₃ v₃ screen
  have t₃ := radical_sign m₃.va h₃ n2 n3 p₃
  have r₃ := solved m₃ screen d₃ p₃ t₃
  have y₂ : a₂.y = b₂.y := A.point3.symm.trans (r₃.point.trans B.point3)
  obtain ⟨d₂,p₂⟩ := signed_stage m₂ v₂ y₂
  have t₂ := radical_sign m₂.va h₂ n2 n3 p₂
  have r₂ := solved m₂ y₂ d₂ p₂ t₂
  have y₁ : a₁.y = b₁.y := A.point2.symm.trans (r₂.point.trans B.point2)
  obtain ⟨d₁,p₁⟩ := signed_stage m₁ v₁ y₁
  have gapEq := A.spacing.trans (r₂.length.trans B.spacing.symm)
  have t₁ : s₁ = 1 := scalar_cancel B.gap (by grind only)
  exact ⟨t₁,t₂,t₃,solved m₁ y₁ d₁ p₁ t₁,r₂,r₃⟩

#print axioms signRemoval
end Wedge.Spatial

/-! Spatial separation without automorphisms. The field on a slice
moving the current rotor differs from the field on a slice moving
an earlier rotor. The two roles are deliberately independent. -/
namespace Wedge.Spatial
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals

variable {K : Type} [Field K]

private theorem sign_mem (F : Base K) {s : K} (h : s*s = 1) : F.mem s := by
  have prod : (s-1)*(s+1) = 0 := by grind only
  cases Field.of_mul_eq_zero prod with
  | inl e => rw [show s = 1 by grind only]; exact F.one
  | inr e => rw [show s = 0-1 by grind only]; exact F.sub F.zero F.one

private theorem scale_mem {F : Base K} {s : K} {x : K × K}
    (hs : F.mem s) (hx : F.vec x) : F.vec (scale s x) :=
  ⟨F.mul hs hx.1, F.mul hs hx.2⟩

private theorem screen_mem {a : Stage K} (F : Base K) (va : a.Valid)
    (p : F.vec a.p) (r : F.vec a.r) (u : F.vec a.u) (d : F.mem a.d)
    (z : F.mem (a.H/a.Z)) : F.vec a.y := by
  have hc : F.vec a.c := F.advance_mem p (F.add F.three d) r
  have hb : F.mem a.B := F.div (F.sub d (F.dot_mem u hc))
    (F.sub F.one (F.dot_mem u r)) va.hden
  have hw : F.vec a.w := ⟨F.add r.1 u.1, F.add r.2 u.2⟩
  rw [place a va]
  exact F.advance_mem hc (F.mul hb (F.sub z F.one)) hw

/-- Data of a preceding stage over a field. No ray or root of the
alternate stage is required as input. -/
structure PriorStage (F : Base K) (a b : Stage K) : Prop where
  u : F.vec a.u
  H : F.mem a.H
  Z : F.mem a.Z
  d : F.mem a.d
  d' : F.mem b.d

/-- Carry both entrance points and the true incident momentum through
one entire stage using only the true upstream field and constants. -/
theorem carry {F : Base K} {a b : Stage K} {s : K}
    (m : Match a b s) (z : PriorStage F a b)
    (pa : F.vec a.p) (pb : F.vec b.p) (q : F.vec a.q) :
    F.vec a.y ∧ F.vec b.y ∧ F.vec (advance a.q (a.H-a.Z) a.u) := by
  have r : F.vec a.r := F.inside_mem q z.H m.va.hH
  have axial := F.div z.H z.Z m.va.hZ
  have hs := sign_mem F m.sign
  refine ⟨screen_mem F m.va pa r z.u z.d axial,
    screen_mem F m.vb pb ?_ ?_ z.d' ?_, F.advance_mem q (F.sub z.H z.Z) z.u⟩
  · rw [m.slope]; exact scale_mem hs r
  · rw [m.face]; exact scale_mem hs z.u
  · rw [m.axial]; exact axial

private theorem irr_coord (F : Base K) (x y H q s : K)
    (hx : F.mem x) (hy : F.mem y) (hq : F.mem q)
    (hh : ¬ F.mem H) (nz : H ≠ 0) (nq : q ≠ 0) (n3 : (3:K) ≠ 0)
    (hs : s*s = 1) (e : y = x + 3*(1-s)*(q/H)) : s = 1 := by
  have rel : 3*(1-s)*q + H*(x-y) = 0 := by
    rw [Field.div_eq_mul_inv] at e
    have inv := Field.mul_inv_cancel nz
    grind only
  have h := (F.separate hh (F.mul (F.mul F.three
    (F.sub F.one (sign_mem F hs))) hq) (F.sub hx hy) rel).1
  have t := (Field.of_mul_eq_zero ((Field.of_mul_eq_zero h).resolve_right nq)).resolve_left n3
  grind only

theorem spatialSeparation {F : Base K} {a b : Stage K} {s : K}
    (m : Match a b s) (pa : F.vec a.p) (pb : F.vec b.p) (q : F.vec a.q)
    (irr : ¬ F.mem a.H) (nq : a.q.1 ≠ 0 ∨ a.q.2 ≠ 0) (n3 : (3:K) ≠ 0)
    (e : b.p = advance a.p (3*(1-s)) a.r) : s = 1 := by
  cases nq with
  | inl nx =>
    exact irr_coord F _ _ _ _ _ pa.1 pb.1 q.1 irr m.va.hH nx n3 m.sign
      (congrArg Prod.fst e)
  | inr ny =>
    exact irr_coord F _ _ _ _ _ pa.2 pb.2 q.2 irr m.va.hH ny n3 m.sign
      (congrArg Prod.snd e)

/-- Here the field freezes the earlier rotors while the current one
moves. The direction has nonconstant slope relative to this field. -/
structure MovingLine (a b : Stage K) where
  F : Base K
  c : F.vec a.c
  c' : F.vec b.c
  nx : a.w.1 ≠ 0
  slope : ¬ F.mem (a.w.2/a.w.1)

theorem fieldCenters {a b : Stage K} {s : K} (m : Match a b s)
    (v : MovingLine a b) (same : a.y = b.y) : a.c = b.c := by
  have ha := a.incident m.va
  have hb := b.incident m.vb
  rw [← same, m.line] at hb
  have line : det a.c a.w = det b.c a.w := by
    have ns : s ≠ 0 := by
      intro h
      apply Field.zero_ne_one (α := K)
      have := m.sign
      grind only
    apply scalar_cancel ns
    simp only [det, scale] at ha hb ⊢
    grind only
  have rel : b.c.2 - a.c.2 + (a.w.2/a.w.1)*(a.c.1 - b.c.1) = 0 := by
    rw [Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel v.nx
    unfold det at line
    grind only
  have ⟨u,t⟩ := v.F.separate v.slope (v.F.sub v.c'.2 v.c.2) (v.F.sub v.c.1 v.c'.1) rel
  apply Prod.ext <;> grind only

private theorem field_stage {a b : Stage K} {s : K} (m : Match a b s)
    (v : MovingLine a b) (same : a.y = b.y) :
    a.d = s*b.d ∧ b.p = advance a.p (3*(1-s)) a.r := by
  have hc := fieldCenters m v same
  have hd := distance m (.inl v.nx) same hc
  refine ⟨hd, ?_⟩
  simp only [Stage.c, center, advance, m.slope, scale, Prod.mk.injEq] at hc ⊢
  grind only

/-- A single upstream tower suffices. F contains the first stage,
L the first two stages. The first entrance coordinates are constants
on either slice. The stage-2 glass root belongs to L by construction. -/
structure SpatialData (F L : Base K) (a₁ a₂ a₃ b₁ b₂ : Stage K) : Prop where
  start : F.vec a₁.p
  start' : F.vec b₁.p
  launch : F.vec a₁.q
  first : PriorStage F a₁ b₁
  second : PriorStage L a₂ b₂
  up : ∀ {x}, F.mem x → L.mem x
  outside₂ : ¬ F.mem a₂.H
  outside₃ : ¬ L.mem a₃.H
  nonzero₂ : a₂.q.1 ≠ 0 ∨ a₂.q.2 ≠ 0
  nonzero₃ : a₃.q.1 ≠ 0 ∨ a₃.q.2 ≠ 0

/-- Three-stage spatial recovery with no automorphisms or conjugation
hypotheses. The root exclusions are hypotheses about the true scanner
alone. No subfield containments for intermediate alternate rays, points,
or roots are assumed in SpatialData. -/
theorem signRemovalFromTower
    {a₁ a₂ a₃ b₁ b₂ b₃ : Stage K} {s₁ s₂ s₃ : K}
    {F L : Base K} (inputs : SpatialData F L a₁ a₂ a₃ b₁ b₂)
    (A : Stack a₁ a₂ a₃) (B : Stack b₁ b₂ b₃)
    (m₁ : Match a₁ b₁ s₁) (m₂ : Match a₂ b₂ s₂) (m₃ : Match a₃ b₃ s₃)
    (v₁ : MovingLine a₁ b₁) (v₂ : MovingLine a₂ b₂) (v₃ : MovingLine a₃ b₃)
    (n3 : (3:K) ≠ 0) (screen : a₃.y = b₃.y) :
    s₁ = 1 ∧ s₂ = 1 ∧ s₃ = 1 ∧
    Recovered a₁ b₁ ∧ Recovered a₂ b₂ ∧ Recovered a₃ b₃ := by
  obtain ⟨pa,pb,q⟩ := carry m₁ inputs.first inputs.start inputs.start' inputs.launch
  rw [← A.point2] at pa
  rw [← B.point2] at pb
  rw [← A.air2] at q
  have liftVec : ∀ {x : K × K}, F.vec x → L.vec x :=
    fun h => ⟨inputs.up h.1, inputs.up h.2⟩
  obtain ⟨pc,pd,r⟩ := carry m₂ inputs.second (liftVec pa) (liftVec pb) (liftVec q)
  rw [← A.point3] at pc
  rw [← B.point3] at pd
  rw [← A.air3] at r
  obtain ⟨d₃,p₃⟩ := field_stage m₃ v₃ screen
  have t₃ := spatialSeparation m₃ pc pd r inputs.outside₃ inputs.nonzero₃ n3 p₃
  have r₃ := solved m₃ screen d₃ p₃ t₃
  have y₂ : a₂.y = b₂.y := A.point3.symm.trans (r₃.point.trans B.point3)
  obtain ⟨d₂,p₂⟩ := field_stage m₂ v₂ y₂
  have t₂ := spatialSeparation m₂ pa pb q inputs.outside₂ inputs.nonzero₂ n3 p₂
  have r₂ := solved m₂ y₂ d₂ p₂ t₂
  have y₁ : a₁.y = b₁.y := A.point2.symm.trans (r₂.point.trans B.point2)
  obtain ⟨d₁,p₁⟩ := field_stage m₁ v₁ y₁
  have gapEq := A.spacing.trans (r₂.length.trans B.spacing.symm)
  have t₁ : s₁ = 1 := scalar_cancel B.gap (by grind only)
  exact ⟨t₁,t₂,t₃,solved m₁ y₁ d₁ p₁ t₁,r₂,r₃⟩

#print axioms signRemovalFromTower
end Wedge.Spatial

/-! Recover the last center before angular alignment. The field C
contains frozen data, and the field F also contains both rotating
directions on the common phase cover. -/
namespace Wedge.Spatial
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals
variable {K : Type} [Field K]

/-- Linear independence of the three functions 1, cos and sin over
the frozen field in a rotor chart. -/
def RotorIndependent (C : Base K) (e : K × K) : Prop :=
  ∀ {x y z : K}, C.mem x → C.mem y → C.mem z →
    x + y*e.1 + z*e.2 = 0 → x = 0 ∧ y = 0 ∧ z = 0

theorem movingFromRotor {a b : Stage K} (C : Base K) (s : K) (e : K × K)
    (ca : C.vec a.c) (cb : C.vec b.c) (r : C.vec a.r)
    (cs : C.mem s) (ns : s ≠ 0) (u : a.u = scale s e)
    (ind : RotorIndependent C e) : Nonempty (MovingLine a b) := by
  have nx : a.w.1 ≠ 0 := by
    intro h
    simp only [Stage.w, direction, u, scale] at h
    exact ns (ind r.1 cs C.zero (by grind only)).2.1
  refine ⟨⟨C,ca,cb,nx,?_⟩⟩
  intro hm
  let k := a.w.2/a.w.1
  have ratio : k*a.w.1 = a.w.2 := Field.div_mul_cancel nx
  simp only [Stage.w, direction, u, scale] at ratio
  exact ns (ind (C.sub r.2 (C.mul hm r.1)) (C.sub C.zero (C.mul hm cs)) cs
    (by change a.r.2-k*a.r.1+(0-k*s)*e.1+s*e.2 = 0; grind only)).2.2

/-- Cramer's rule. Nonparallel lines over F intersect in F. -/
theorem irrationalIncidence {F : Base K} {y a b w t : K × K}
    (ca : F.vec a) (cb : F.vec b) (hw : F.vec w) (ht : F.vec t)
    (irr : ¬ F.vec y) (e : det y w = det a w) (f : det y t = det b t) :
    det w t = 0 := by
  by_cases hz : det w t = 0
  · exact hz
  exfalso
  apply irr
  have h := F.det_mem hw ht
  have r := F.det_mem ca hw
  have s := F.det_mem cb ht
  have coord (i j k : K) (hi : F.mem i) (hj : F.mem j)
      (eq : i*det b t - j*det a w = k*det w t) : F.mem k := by
    have m := F.div (F.sub (F.mul hi s) (F.mul hj r)) h hz
    rw [eq, Field.div_eq_mul_inv, Semiring.mul_assoc, Field.mul_inv_cancel hz,
      Semiring.mul_one] at m
    exact m
  constructor
  · apply coord _ _ _ hw.1 ht.1
    unfold det at *
    grind only
  · apply coord _ _ _ hw.2 ht.2
    unfold det at *
    grind only

theorem commonCenter {a b : Stage K} {F : Base K}
    (va : a.Valid) (vb : b.Valid) (v : MovingLine a b)
    (ca : F.vec a.c) (cb : F.vec b.c) (wa : F.vec a.w) (wb : F.vec b.w)
    (nb : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0)
    (irr : ¬ F.vec a.y) (same : a.y = b.y) :
    det a.w b.w = 0 ∧ a.c = b.c := by
  have ha := a.incident va
  have hb := b.incident vb
  rw [← same] at hb
  have par := irrationalIncidence ca cb wa wb irr ha hb
  have aux : det (a.y.1-b.c.1,a.y.2-b.c.2) b.w = 0 := by
    unfold det at hb ⊢
    grind only
  have h := sharedDirection _ _ _ nb aux par
  have eq : det a.c a.w = det b.c a.w := by
    unfold det at ha h ⊢
    grind only
  have rel : b.c.2-a.c.2 + (a.w.2/a.w.1)*(a.c.1-b.c.1) = 0 := by
    rw [Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel v.nx
    unfold det at eq
    grind only
  obtain ⟨y,x⟩ := v.F.separate v.slope (v.F.sub v.c'.2 v.c.2) (v.F.sub v.c.1 v.c'.1) rel
  refine ⟨par, ?_⟩
  apply Prod.ext <;> grind only

#print axioms commonCenter
#print axioms movingFromRotor
end Wedge.Spatial

namespace Wedge.Spatial
open Lean.Grind Wedge.Terminal Wedge.LastAxis Wedge.Radicals
variable {K : Type} [Field K]

/-- A nonzero flight along a nonvertical line exposes the irrational
exit momentum in the first screen coordinate. -/
theorem irrationalSpot {a b : Stage K} {F : Base K}
    (va : a.Valid) (v : MovingLine a b) (fc : F.vec a.c)
    (fw : F.vec a.w) (fh : F.mem a.H) (fb : F.mem a.B)
    (nb : a.B ≠ 0) (nz : ¬ F.mem a.Z) : ¬ F.vec a.y := by
  intro hy
  have rel : a.B*a.w.1*a.H + a.Z*((a.c.1-a.y.1) - a.B*a.w.1) = 0 := by
    rw [place a va]
    simp only [advance, Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel va.hZ
    grind only
  have h := (F.separate nz (F.mul (F.mul fb fw.1) fh)
    (F.sub (F.sub fc.1 hy.1) (F.mul fb fw.1)) rel).1
  exact v.nx ((Field.of_mul_eq_zero ((Field.of_mul_eq_zero h).resolve_right va.hH)).resolve_left nb)

/-- Derive the parallelism and center equality before comparing the
angular phases of the two last prisms. -/
theorem commonCenterFromExit {a b : Stage K} {F : Base K}
    (va : a.Valid) (vb : b.Valid) (v : MovingLine a b)
    (ca : F.vec a.c) (cb : F.vec b.c) (wa : F.vec a.w) (wb : F.vec b.w)
    (nb : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0) (fh : F.mem a.H) (fb : F.mem a.B)
    (bn : a.B ≠ 0) (nz : ¬ F.mem a.Z) (same : a.y = b.y) :
    det a.w b.w = 0 ∧ a.c = b.c :=
  commonCenter va vb v ca cb wa wb nb (irrationalSpot va v ca wa fh fb bn nz) same

theorem rotor_nonzero {C : Base K} {e h : K × K}
    (ind : RotorIndependent C e) (ch : C.vec h) : h.1+e.1 ≠ 0 := by
  intro hx
  exact Field.zero_ne_one (α := K)
    (ind ch.1 C.one C.zero (by grind only)).2.1.symm

#print axioms commonCenterFromExit
#print axioms rotor_nonzero
end Wedge.Spatial
