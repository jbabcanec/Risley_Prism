import Init

/-! Exact one-screen line identity from the tilted-surface intersection
and tangential momentum conservation. The scalar field may be complex.
No square-root choice or approximate optical model is used. -/

namespace Wedge.Terminal
open Lean.Grind

universe u
variable {K : Type u} [Field K]

def dot (a b : K × K) : K := a.1 * b.1 + a.2 * b.2

def det (a b : K × K) : K := a.1 * b.2 - a.2 * b.1

def advance (p : K × K) (s : K) (v : K × K) : K × K :=
  (p.1 + s * v.1, p.2 + s * v.2)

/-- Internal slope, with H the axial glass momentum. -/
def inside (q : K × K) (H : K) : K × K := (q.1 / H, q.2 / H)

/-- Snell tangential law Q = q + (H - Z) u followed by division by
the outgoing axial momentum Z. -/
def outside (q u : K × K) (H Z : K) : K × K :=
  ((q.1 + (H - Z) * u.1) / Z, (q.2 + (H - Z) * u.2) / Z)

/-- t is the height of the tilted exit above the nominal exit plane. -/
def intersection (p r u : K × K) (t : K) : Prop :=
  t = dot u (advance p (3 + t) r)

def center (p r : K × K) (d : K) : K × K := advance p (3 + d) r

def direction (r u : K × K) : K × K := (r.1 + u.1, r.2 + u.2)

def flight (p r u : K × K) (d : K) : K :=
  (d - dot u (center p r d)) / (1 - dot u r)

def spot (p q u : K × K) (H Z d t : K) : K × K :=
  advance (advance p (3 + t) (inside q H)) (d - t) (outside q u H Z)

theorem flight_eq (p r u : K × K) (d t : K)
    (hit : intersection p r u t) (h : 1 - dot u r ≠ 0) :
    d - t = flight p r u d := by
  have hx : (d - t) * (1 - dot u r) = d - dot u (center p r d) := by
    unfold intersection at hit
    simp only [dot, center, advance] at hit ⊢
    grind only
  unfold flight
  rw [← hx, Field.div_eq_mul_inv, Semiring.mul_assoc,
      Field.mul_inv_cancel h, Semiring.mul_one]

theorem snell_coordinate (q u H Z : K) (hH : H ≠ 0) (hZ : Z ≠ 0) :
    (q + (H - Z) * u) / Z = q / H + (H / Z - 1) * (q / H + u) := by
  simp only [Field.div_eq_mul_inv]
  have h := Field.mul_inv_cancel hH
  have k := Field.mul_inv_cancel hZ
  grind only

/-- Equation (2) of optical_rigidity.md, with c and B expanded by
center and flight. The nonzero guards are precisely the divisors. -/
theorem terminal_position (p q u : K × K) (H Z d t : K)
    (hH : H ≠ 0) (hZ : Z ≠ 0) (hit : intersection p (inside q H) u t)
    (h : 1 - dot u (inside q H) ≠ 0) :
    spot p q u H Z d t =
      advance (center p (inside q H) d)
        (flight p (inside q H) u d * (H / Z - 1))
        (direction (inside q H) u) := by
  rw [← flight_eq _ _ _ d t hit h]
  apply Prod.ext
  · simp only [spot, center, direction, advance, inside, outside,
      snell_coordinate q.1 u.1 H Z hH hZ]
    grind only
  · simp only [spot, center, direction, advance, inside, outside,
      snell_coordinate q.2 u.2 H Z hH hZ]
    grind only

/-- The screen position is collinear with the center and the given
direction. If the direction vanishes, the position equals the center. -/
theorem terminal_determinant (p q u : K × K) (H Z d t : K)
    (hH : H ≠ 0) (hZ : Z ≠ 0) (hit : intersection p (inside q H) u t)
    (h : 1 - dot u (inside q H) ≠ 0) :
    let y := spot p q u H Z d t
    let c := center p (inside q H) d
    det (y.1 - c.1, y.2 - c.2) (direction (inside q H) u) = 0 := by
  rw [terminal_position _ _ _ _ _ _ _ hH hZ hit h]
  simp only [det, advance]
  grind only

end Wedge.Terminal



/-! Conditional last-axis obstruction for the three-prism model.

Work in a common algebraically closed ambient field if the H conjugation
does not preserve the smaller extension containing E. Only the indicated
algebraic action is used. Existence of the conjugations is a separate
function-field question. -/

namespace Wedge.LastAxis
open Lean.Grind

variable {K : Type} [Field K]

/-- The algebraic operations needed to transport the incidence equation. -/
structure Action (K : Type) [Field K] where
  act : K → K
  zero : act 0 = 0
  add : ∀ x y, act (x + y) = act x + act y
  sub : ∀ x y, act (x - y) = act x - act y
  mul : ∀ x y, act (x * y) = act x * act y

open Wedge.Terminal

private theorem cancel {x y : K} (nx : x ≠ 0) (h : x*y = 0) : y = 0 :=
  (Field.of_mul_eq_zero h).resolve_left nx

/-- Eliminate the coefficient of the line offset using the two E branches.
Here W = D H - P, A = H [c-c',w] and L = [q + H u,w]. -/
theorem eliminateE (W P E A B L : K)
    (hne : (2:K) ≠ 0) (en : E ≠ 0) (pn : W+P ≠ 0) (bn : B ≠ 0)
    (plus : (W+E)*A + (P-E)*(B*L) = 0)
    (minus : (W-E)*A + (P+E)*(B*L) = 0) : L = 0 := by
  have h : 2*(E*((W+P)*(B*L))) = 0 := by grind
  exact cancel bn (cancel pn (cancel en (cancel hne h)))

/-- The two H branches force both columns parallel to the same direction. -/
theorem eliminateH (H Q U : K) (hne : (2:K) ≠ 0) (hn : H ≠ 0)
    (plus : Q + H*U = 0) (minus : Q + (-H)*U = 0) : Q = 0 ∧ U = 0 := by
  have h : 2*(H*U) = 0 := by grind
  have hu := cancel hn (cancel hne h)
  exact ⟨by grind, hu⟩

theorem sharedDirection (q u w : K × K) (nw : w.1 ≠ 0 ∨ w.2 ≠ 0)
    (a : det q w = 0) (b : det u w = 0) : det q u = 0 := by
  unfold det at *
  cases nw with
  | inl h => apply cancel h; grind
  | inr h => apply cancel h; grind

/-- Let w be the competing line direction. From the exact last-stage
identity, H/Z - 1 = (P-E)/(W+E) where W = D H - P. Clearing the
denominators H and W+E gives the hypothesis line, with A = H [c-c',w].
The two actions need not commute. The second acts only after E is gone. -/
theorem lastAxis (q u w : K × K) (W P E H A B : K)
    (s t : Action K) (hne : (2:K) ≠ 0)
    (en : E ≠ 0) (hn : H ≠ 0) (pn : W+P ≠ 0) (bn : B ≠ 0)
    (nw : w.1 ≠ 0 ∨ w.2 ≠ 0)
    (sE : s.act E = -E) (sW : s.act W = W) (sP : s.act P = P)
    (sA : s.act A = A) (sB : s.act B = B)
    (sL : s.act (det q w + H * det u w) = det q w + H * det u w)
    (tH : t.act H = -H) (tQ : t.act (det q w) = det q w)
    (tU : t.act (det u w) = det u w)
    (line : (W+E)*A + (P-E)*(B*(det q w + H*det u w)) = 0) :
    det q u = 0 := by
  have other := congrArg s.act line
  rw [s.add, s.mul, s.add, sW, sE, sA, s.mul, s.sub, sP, sE, s.mul,
      sB, sL, s.zero] at other
  have l := eliminateE W P E A B _ hne en pn bn line (by grind)
  have otherH := congrArg t.act l
  rw [t.add, tQ, t.mul, tH, tU, t.zero] at otherH
  obtain ⟨a,b⟩ := eliminateH H _ _ hne hn l otherH
  exact sharedDirection q u w nw a b

#print axioms lastAxis
/-- Direct form in terms of the two measured coordinates y and the planes.
For each coordinate i, the position relation below clears both H and
W+E from y = c + B (P-E)/(W+E) (q/H+u). The candidate line has
origin a and nonzero direction w. -/
theorem incidenceObstruction (q u w c a y : K × K) (W P E H B : K)
    (s t : Action K) (hne : (2:K) ≠ 0)
    (en : E ≠ 0) (hn : H ≠ 0) (pn : W+P ≠ 0) (bn : B ≠ 0)
    (nw : w.1 ≠ 0 ∨ w.2 ≠ 0)
    (sE : s.act E = -E) (sW : s.act W = W) (sP : s.act P = P)
    (sH : s.act H = H) (sB : s.act B = B)
    (sC : s.act (det c w) = det c w)
    (sA : s.act (det a w) = det a w)
    (sQ : s.act (det q w) = det q w)
    (sU : s.act (det u w) = det u w)
    (tH : t.act H = -H) (tQ : t.act (det q w) = det q w)
    (tU : t.act (det u w) = det u w)
    (horizontal : (W+E)*H*(y.1-c.1) = (P-E)*B*(q.1+H*u.1))
    (vertical : (W+E)*H*(y.2-c.2) = (P-E)*B*(q.2+H*u.2))
    (incidence : det y w = det a w) :
    det q u = 0 := by
  have pos : (W+E)*H*(det y w - det c w) =
      (P-E)*B*(det q w + H*det u w) := by
    have h := congrArg (fun x => x * w.2) horizontal
    have v := congrArg (fun x => x * w.1) vertical
    unfold det
    grind
  rw [incidence] at pos
  apply lastAxis q u w W P E H (H*(det c w - det a w)) B s t
    hne en hn pn bn nw sE sW sP _ sB _ tH tQ tU
  · grind
  · rw [s.mul, sH, s.sub, sC, sA]
  · rw [s.add, sQ, s.mul, sH, sU]

#print axioms incidenceObstruction
end Wedge.LastAxis

namespace Wedge.LastAxis
open Lean.Grind Wedge.Terminal

variable {K : Type} [Field K]

/-- A single terminal stage. The tilt height is zeta, while Z denotes
the outgoing axial momentum. -/
structure Stage (K : Type) where
  p : K × K
  q : K × K
  u : K × K
  H : K
  Z : K
  d : K
  zeta : K

namespace Stage
variable (a : Stage K)

def r := inside a.q a.H
def c := center a.p a.r a.d
def w := direction a.r a.u
def B := flight a.p a.r a.u a.d
def y := spot a.p a.q a.u a.H a.Z a.d a.zeta
def D := 1 + dot a.u a.u
def P := a.H - dot a.u a.q
def W := a.D * a.H - a.P

structure Valid : Prop where
  hH : a.H ≠ 0
  hZ : a.Z ≠ 0
  hden : 1 - dot a.u a.r ≠ 0
  hit : intersection a.p a.r a.u a.zeta

theorem incident (v : a.Valid) : det a.y a.w = det a.c a.w := by
  have h := terminal_determinant a.p a.q a.u a.H a.Z a.d a.zeta v.hH v.hZ v.hit v.hden
  change det (a.y.1 - a.c.1, a.y.2 - a.c.2) a.w = 0 at h
  simp only [det] at h ⊢
  grind only

private theorem clear_coord (q u H Z c D W P E B : K)
    (hH : H ≠ 0) (hZ : Z ≠ 0) (hD : D ≠ 0)
    (hw : W = D * H - P) (hz : Z = H - (P - E) / D) :
    (W+E)*H*(c+B*(H/Z-1)*(q/H+u)-c) = (P-E)*B*(q+H*u) := by
  have hx : W + E = D * Z := by
    rw [hw, hz, Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel hD
    grind only
  have hratio : (W+E)*(H/Z-1) = P-E := by
    rw [Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel hZ
    grind only
  have hr : H*(q/H+u) = q+H*u := by
    rw [Field.div_eq_mul_inv]
    have inv := Field.mul_inv_cancel hH
    grind only
  rw [← hratio, ← hr]
  grind only

theorem cleared (v : a.Valid) (E : K) (hD : a.D ≠ 0)
    (hz : a.Z = a.H - (a.P - E) / a.D) :
    (a.W+E)*a.H*(a.y.1-a.c.1) = (a.P-E)*a.B*(a.q.1+a.H*a.u.1) ∧
    (a.W+E)*a.H*(a.y.2-a.c.2) = (a.P-E)*a.B*(a.q.2+a.H*a.u.2) := by
  have h : a.y = advance a.c (a.B * (a.H/a.Z-1)) a.w :=
    terminal_position a.p a.q a.u a.H a.Z a.d a.zeta v.hH v.hZ v.hit v.hden
  rw [h]
  exact ⟨clear_coord a.q.1 a.u.1 a.H a.Z a.c.1 a.D a.W a.P E a.B v.hH v.hZ hD rfl hz,
         clear_coord a.q.2 a.u.2 a.H a.Z a.c.2 a.D a.W a.P E a.B v.hH v.hZ hD rfl hz⟩

end Stage

/-- A genuine coincidence of two propagated spots forces the first
stage's incident momentum parallel to its surface slope, provided the
displayed conjugation actions exist. The second stage only needs its
geometric incidence. No genericity or existence of actions is assumed
to follow from agreement of two measured points. -/
theorem opticalBridge (a b : Stage K) (E : K) (s t : Action K)
    (va : a.Valid) (vb : b.Valid)
    (hne : (2:K) ≠ 0) (en : E ≠ 0) (dn : a.D ≠ 0) (bn : a.B ≠ 0)
    (nw : b.w.1 ≠ 0 ∨ b.w.2 ≠ 0)
    (hz : a.Z = a.H - (a.P - E) / a.D)
    (sE : s.act E = -E) (sW : s.act a.W = a.W) (sP : s.act a.P = a.P)
    (sH : s.act a.H = a.H) (sB : s.act a.B = a.B)
    (sC : s.act (det a.c b.w) = det a.c b.w)
    (sA : s.act (det b.c b.w) = det b.c b.w)
    (sQ : s.act (det a.q b.w) = det a.q b.w)
    (sU : s.act (det a.u b.w) = det a.u b.w)
    (tH : t.act a.H = -a.H)
    (tQ : t.act (det a.q b.w) = det a.q b.w)
    (tU : t.act (det a.u b.w) = det a.u b.w)
    (agree : a.y = b.y) : det a.q a.u = 0 := by
  have pn : a.W + a.P ≠ 0 := by
    have h : a.W + a.P = a.D * a.H := by unfold Stage.W; grind only
    rw [h]
    intro prod
    exact va.hH ((Field.of_mul_eq_zero prod).resolve_left dn)
  obtain ⟨horizontal, vertical⟩ := a.cleared va E dn hz
  have incidence : det a.y b.w = det b.c b.w := by rw [agree]; exact b.incident vb
  exact incidenceObstruction a.q a.u b.w a.c b.c a.y a.W a.P E a.H a.B
    s t hne en va.hH pn bn nw sE sW sP sH sB sC sA sQ sU tH tQ tU
    horizontal vertical incidence

#print axioms opticalBridge
#print axioms Wedge.Terminal.terminal_position
#print axioms Wedge.Terminal.terminal_determinant
end Wedge.LastAxis
