import Init

/-! Exact physical readout from optical invariants at two consecutive ticks.
Angles and the clock use charts restricted to the admitted prior.
No transcendental identities, existence of solutions, or recovery of
the optical invariants from the data are postulated as Lean axioms. -/

namespace Wedge.Readout
open Lean.Grind Std

variable {K : Type} [Field K]
abbrev Plane (K : Type) := K × K

def inner (x y : Plane K) := x.1*y.1 + x.2*y.2
def cross (x y : Plane K) := x.1*y.2 - x.2*y.1
def times (s : K) (x : Plane K) : Plane K := (s*x.1,s*x.2)
def over (x : Plane K) (s : K) : Plane K := (x.1/s,x.2/s)
def plus (x y : Plane K) : Plane K := (x.1+y.1,x.2+y.2)
def minus (x y : Plane K) : Plane K := (x.1-y.1,x.2-y.2)
def turn (cs x : Plane K) : Plane K :=
  (cs.1*x.1-cs.2*x.2,cs.2*x.1+cs.1*x.2)
def step (x y : Plane K) : Plane K :=
  (inner x y / inner x x, cross x y / inner x x)

theorem rotation (cs x : Plane K) (nx : inner x x ≠ 0) :
    step x (turn cs x) = cs := by
  have h : inner x (turn cs x) = cs.1 * inner x x := by
    unfold inner turn
    grind only
  have k : cross x (turn cs x) = cs.2 * inner x x := by
    unfold cross inner turn
    grind only
  simp only [step, h, k, Field.div_eq_mul_inv, Semiring.mul_assoc, Field.mul_inv_cancel nx, Semiring.mul_one]

variable [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K]

theorem rootUnique {x y : K} (hx : 0 < x) (hy : 0 < y) (eq : x*x = y*y) :
    x = y := by
  have h : (x-y)*(x+y) = 0 := by grind only
  cases Field.of_mul_eq_zero h with
  | inl t => grind only
  | inr t => grind

theorem sizeNeZero {x : Plane K} (hx : x.1 ≠ 0 ∨ x.2 ≠ 0) : inner x x ≠ 0 := by
  have a := OrderedRing.sq_nonneg (a := x.1)
  have b := OrderedRing.sq_nonneg (a := x.2)
  unfold inner
  cases hx with
  | inl h => have := OrderedRing.sq_pos h; grind
  | inr h => have := OrderedRing.sq_pos h; grind

structure Beam (K : Type) where
  q : Plane K
  H : K
  z : K

def Beam.r (a : Beam K) := over a.q a.H
def Beam.s (a : Beam K) := over a.q a.z

structure ValidBeam (a : Beam K) (n : K) : Prop where
  forward : 0 < a.z
  transmitted : 0 < a.H
  index : 0 < n
  air : a.z*a.z + inner a.q a.q = 1
  glass : a.H*a.H + inner a.q a.q = n*n

private theorem positiveNe {x : K} (h : 0 < x) : x ≠ 0 := by grind

theorem momentum {a : Beam K} {n : K} (v : ValidBeam a n) :
    a.q = times a.H a.r := by
  have h := positiveNe v.transmitted
  apply Prod.ext
  · change a.q.1 = a.H * (a.q.1 / a.H)
    rw [CommSemiring.mul_comm, Field.div_mul_cancel h]
  · change a.q.2 = a.H * (a.q.2 / a.H)
    rw [CommSemiring.mul_comm, Field.div_mul_cancel h]

theorem glassEquation {a : Beam K} {n : K} (v : ValidBeam a n) :
    a.H*a.H * (1+inner a.r a.r) = n*n := by
  have h := v.glass
  rw [momentum v] at h
  simp only [inner, times] at h ⊢
  grind only

private theorem denominator {x : Plane K} : 1+inner x x ≠ 0 := by
  have h := OrderedRing.sq_nonneg (a := x.1)
  have j := OrderedRing.sq_nonneg (a := x.2)
  have k := OrderedRing.zero_lt_one (R := K)
  unfold inner
  grind

theorem glassAxial {a : Beam K} {n : K} (v : ValidBeam a n) :
    a.H*a.H = n*n / (1+inner a.r a.r) := by
  rw [← glassEquation v, Field.div_eq_mul_inv, Semiring.mul_assoc,
    Field.mul_inv_cancel denominator, Semiring.mul_one]

theorem beamUnique {a b : Beam K} {n m : K}
    (va : ValidBeam a n) (vb : ValidBeam b m)
    (index : n*n = m*m) (ray : a.r = b.r) : a = b := by
  have hs : a.H*a.H = b.H*b.H := by rw [glassAxial va, glassAxial vb, index, ray]
  have h := rootUnique va.transmitted vb.transmitted hs
  have q : a.q = b.q := by rw [momentum va, momentum vb, h, ray]
  have u := va.air
  have v := vb.air
  rw [q] at u
  have z := rootUnique va.forward vb.forward (by grind only)
  cases a; cases b
  simp_all only

/-- The positive square root in the external slope formula is n z / H. -/
theorem externalSlope {a : Beam K} {n : K} (v : ValidBeam a n) :
    ∃ D : K, 0 < D ∧ D*D = 1-(n*n-1)*inner a.r a.r ∧
      a.s = over (times n a.r) D := by
  let D := n*a.z / a.H
  have dh : D*a.H = n*a.z := Field.div_mul_cancel (positiveNe v.transmitted)
  have pos : 0 < D := by
    have hp := OrderedRing.mul_pos v.index v.forward
    rw [← dh] at hp
    have := OrderedRing.mul_pos_iff.mp hp
    have hz := v.transmitted
    grind
  have hg := glassEquation v
  have ha := v.air
  have hi := v.glass
  have hH := positiveNe v.transmitted
  have hsquare : D*D = (1+inner a.r a.r)*(a.z*a.z) := by
    have elim : a.H*(a.H*(D*D-(1+inner a.r a.r)*(a.z*a.z))) = 0 := by grind only
    have := (Field.of_mul_eq_zero ((Field.of_mul_eq_zero elim).resolve_left hH)).resolve_left hH
    grind only
  refine ⟨D,pos,by grind only,?_⟩
  have component (x : K) : x/a.z = n*(x/a.H)/D := by
    have eq : x/a.z*D = n*(x/a.H) := by
      have z := Field.mul_inv_cancel (positiveNe v.forward)
      have h := Field.mul_inv_cancel hH
      simp only [Field.div_eq_mul_inv]
      grind only
    rw [← eq, Field.div_eq_mul_inv (b := D), Semiring.mul_assoc,
      Field.mul_inv_cancel (positiveNe pos), Semiring.mul_one]
  exact Prod.ext (component a.q.1) (component a.q.2)

#print axioms beamUnique
#print axioms externalSlope

/-- The four chart restrictions are part of the timing and angle
contract. The clock returns (cos ω,sin ω), with ω the per-tick angle.
The phase chart uses one representative per full turn. -/
structure Chart (K : Type) [Field K] [LE K] [LT K] where
  tilt : K → K
  phase : K → Plane K
  clock : K → Plane K
  launch : K → K
  wedgeOK : K → Prop
  phaseOK : K → Prop
  speedOK : K → Prop
  beamOK : K → Prop
  wedgeInj : ∀ {x y}, wedgeOK x → wedgeOK y → tilt x = tilt y → x = y
  phaseInj : ∀ {x y}, phaseOK x → phaseOK y → phase x = phase y → x = y
  clockInj : ∀ {x y}, speedOK x → speedOK y → clock x = clock y → x = y
  beamInj : ∀ {x y}, beamOK x → beamOK y → launch x = launch y → x = y
  unit : ∀ {x}, phaseOK x → inner (phase x) (phase x) = 1
  prior : (∀ {x}, wedgeOK x → 0 ≤ tilt x) ∨
          (∀ {x}, phaseOK x → 0 < (phase x).1)

structure Rotor (K : Type) where
  speed : K
  wedge : K
  phase : K
  glass : K

def face (C : Chart K) (a : Rotor K) := times (C.tilt a.wedge) (C.phase a.phase)
def nextFace (C : Chart K) (a : Rotor K) := turn (C.clock a.speed) (face C a)

structure Allowed (C : Chart K) (a : Rotor K) : Prop where
  speed : C.speedOK a.speed
  wedge : C.wedgeOK a.wedge
  phase : C.phaseOK a.phase
  positive : 0 < a.glass
  active : (face C a).1 ≠ 0 ∨ (face C a).2 ≠ 0

private theorem scaleUnique {x : K} {a b : Plane K}
    (n : x ≠ 0) (e : times x a = times x b) : a = b := by
  have one (p q : K) (h : x*p = x*q) : p = q := by
    have hz : x*(p-q) = 0 := by grind only
    have := (Field.of_mul_eq_zero hz).resolve_left n
    grind only
  exact Prod.ext (one _ _ (congrArg Prod.fst e)) (one _ _ (congrArg Prod.snd e))

private theorem normScale (x : K) (u : Plane K) (unit : inner u u = 1) :
    inner (times x u) (times x u) = x*x := by
  simp only [inner, times] at unit ⊢
  grind only

theorem faceReadout {C : Chart K} {a b : Rotor K} (va : Allowed C a)
    (vb : Allowed C b) (e : face C a = face C b) :
    a.wedge = b.wedge ∧ a.phase = b.phase := by
  have sq : C.tilt a.wedge*C.tilt a.wedge = C.tilt b.wedge*C.tilt b.wedge := by
    rw [← normScale _ _ (C.unit va.phase), ← normScale (C.tilt b.wedge) _ (C.unit vb.phase)]
    exact congrArg (fun x => inner x x) e
  have nx : C.tilt a.wedge ≠ 0 := by
    have h := va.active
    simp only [face, times] at h
    grind only
  unfold face at e
  have mag : C.tilt a.wedge = C.tilt b.wedge := by
    have p : (C.tilt a.wedge-C.tilt b.wedge)*(C.tilt a.wedge+C.tilt b.wedge) = 0 := by
      grind only
    cases Field.of_mul_eq_zero p with
    | inl eq => grind only
    | inr eq =>
      cases C.prior with
      | inl pos =>
        have hx := pos va.wedge
        have hy := pos vb.wedge
        grind
      | inr sec =>
        have hx := sec va.phase
        have hy := sec vb.phase
        have ex := congrArg Prod.fst e
        simp only [times] at ex
        have hz : C.tilt a.wedge*((C.phase a.phase).1 + (C.phase b.phase).1) = 0 := by
          grind only
        have := (Field.of_mul_eq_zero hz).resolve_left nx
        grind
  rw [← mag] at e
  exact ⟨C.wedgeInj va.wedge vb.wedge mag,
    C.phaseInj va.phase vb.phase (scaleUnique nx e)⟩

theorem rotorReadout {C : Chart K} {a b : Rotor K} (va : Allowed C a)
    (vb : Allowed C b) (e : face C a = face C b)
    (f : nextFace C a = nextFace C b) (g : a.glass*a.glass = b.glass*b.glass) :
    a = b := by
  obtain ⟨x,y⟩ := faceReadout va vb e
  have n := rootUnique va.positive vb.positive g
  have sa : step (face C a) (nextFace C a) = C.clock a.speed :=
    rotation _ _ (sizeNeZero va.active)
  have sb : step (face C b) (nextFace C b) = C.clock b.speed :=
    rotation _ _ (sizeNeZero vb.active)
  have speed := C.clockInj va.speed vb.speed (sa.symm.trans (by rw [e,f,sb]))
  cases a; cases b
  simp_all only

#print axioms rotorReadout

/-- Eighteen native parameters in physical order. The three rotor records
each carry speed, wedge, phase and glass. -/
structure Native (K : Type) where
  rotor : Fin 3 → Rotor K
  distance : K
  gap : K
  beam : Plane K
  offset : Plane K

def entry (a : Native K) (r : Beam K) := plus a.offset (times 6 r.s)

structure Physical (C : Chart K) (a : Native K) (r : Beam K) : Prop where
  rotors : ∀ i, Allowed C (a.rotor i)
  ray : ValidBeam r (a.rotor 0).glass
  x : C.beamOK a.beam.1
  y : C.beamOK a.beam.2
  tangent : (C.launch a.beam.1,C.launch a.beam.2) = r.s

/-- This is the output required from the optical rigidity argument.
Equality of two raw detector readings alone does not give this input. -/
structure SameOptics (C : Chart K) (a b : Native K) (r t : Beam K) : Prop where
  initial : ∀ i, face C (a.rotor i) = face C (b.rotor i)
  following : ∀ i, nextFace C (a.rotor i) = nextFace C (b.rotor i)
  index : ∀ i, (a.rotor i).glass*(a.rotor i).glass =
    (b.rotor i).glass*(b.rotor i).glass
  point : entry a r = entry b t
  inside : r.r = t.r
  distance : a.distance = b.distance
  gap : a.gap = b.gap

omit [LE K] [LT K] [LawfulOrderLT K] [IsLinearOrder K] [OrderedRing K] in
theorem offsetFormula (a : Native K) (r : Beam K) :
    a.offset = minus (entry a r) (times 6 r.s) := by
  apply Prod.ext <;> simp only [minus, entry, plus] <;> grind only

theorem physicalReadout {C : Chart K} {a b : Native K} {r t : Beam K}
    (ha : Physical C a r) (hb : Physical C b t) (e : SameOptics C a b r t) :
    a = b ∧ r = t := by
  have rotors : a.rotor = b.rotor := funext fun i =>
    rotorReadout (ha.rotors i) (hb.rotors i) (e.initial i) (e.following i) (e.index i)
  have ray := beamUnique ha.ray hb.ray (e.index 0) e.inside
  have tanEq := ha.tangent.trans ((congrArg Beam.s ray).trans hb.tangent.symm)
  have angles : a.beam = b.beam := Prod.ext
    (C.beamInj ha.x hb.x (congrArg Prod.fst tanEq))
    (C.beamInj ha.y hb.y (congrArg Prod.snd tanEq))
  have offset : a.offset = b.offset := by
    rw [offsetFormula a r, offsetFormula b t, e.point, ray]
  have gap := e.gap
  have distance := e.distance
  refine ⟨?_,ray⟩
  cases a; cases b
  simp_all only

#print axioms rotation
#print axioms glassAxial
#print axioms offsetFormula
#print axioms physicalReadout
end Wedge.Readout
