import GermRay
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith

/-!
One variation of the small-wedge witness. Every column is expressed
with the same t² normalization. Beam motion is multiplied by t, source
translation by t², and normalized amplitude motion by t. This permits
one differentiation rule for all fifteen columns.
-/
open Filter Topology
noncomputable section
namespace Wedge.GermJet
open Wedge.Jet
set_option maxHeartbeats 1000000

def recip (a : A) : A :=
  if h : a.val 0 ≠ 0 then ⟨a.val⁻¹, (analytic a).inv h⟩ else 0

theorem recip_val {a : A} (h : 0 < a.val 0) (v : T) : (recip a).val v = (a.val v)⁻¹ := by
  rw [recip, dif_pos h.ne']
  rfl

theorem recip_pos {a : A} (h : 0 < a.val 0) : 0 < (recip a).val 0 := by
  rw [recip_val h]
  exact inv_pos.mpr h

theorem reciprocal {a : A} (h : 0 < a.val 0) : πj a * πj (recip a) = 1 := by
  rw [← map_mul, ← map_one πj]
  apply same
  filter_upwards [(analytic a).continuousAt.eventually_ne h.ne'] with v hv
  change a.val v * (recip a).val v = 1
  rw [recip_val h, mul_inv_cancel₀ hv]

def fixed (v : Vec ℝ) : Vec A := (cn v.1, cn v.2)

structure Column where
  n₁ : A
  n₂ : A
  n₃ : A
  gap : A
  dist : A
  b : Vec ℝ
  u : Vec ℝ
  v : Vec ℝ
  w : Vec ℝ
  x : Vec A
  db : Vec A
  du : Vec A
  dv : Vec A
  dw : Vec A

namespace Column
variable (c : Column)

structure Regular : Prop where
  n₁ : 1 < c.n₁.val 0
  n₂ : 1 < c.n₂.val 0
  n₃ : 1 < c.n₃.val 0
  gap : 0 < c.gap.val 0
  dist : 0 < c.dist.val 0

def r := recip c.n₁
def s := recip c.n₂
def t := recip c.n₃
def L₁ := c.dist + 2*c.gap + 3*c.s + 3*c.t
def L₂ := c.dist + c.gap + 3*c.t
def i := recip c.L₁
def j := recip c.L₂
def k := recip c.dist
def l := recip (c.n₁-1)
def m := recip (c.n₂-1)
def n := recip (c.n₃-1)
def drift := 6 + 2*c.gap + c.dist + 3*(c.r+c.s+c.t)
def origin := sub (add (fixed c.b) (scale (eps*eps) c.db)) (scale (eps*c.drift) c.x)
def U := add (fixed c.u) (scale eps c.du)
def V := add (fixed c.v) (scale eps c.dv)
def W := add (fixed c.w) (scale eps c.dw)
def tilt₁ := scale (c.l*c.i) c.U
def tilt₂ := scale (c.m*c.j) c.V
def tilt₃ := scale (c.n*c.k) c.W

def quadratic : Vec A :=
  let y := add c.x (scale c.i c.U)
  let w := add y (scale c.j c.V)
  let T₁ := subtractTerm c.origin (0,0) c.x c.U c.r c.i c.l
  let T₂ := subtractTerm c.origin T₁ y c.V c.s c.j c.m
  subtractTerm c.origin T₂ w c.W c.t c.k c.n

def base := add (fixed c.b) (scale eps (add (add (fixed c.u) (fixed c.v)) (fixed c.w)))
def correction := add (add (add (add c.db c.du) c.dv) c.dw) c.quadratic

theorem levers (h : c.Regular) : 0 < c.L₁.val 0 ∧ 0 < c.L₂.val 0 := by
  have hd := h.dist
  have hg := h.gap
  have hs : 0 < c.s.val 0 := recip_pos (lt_trans zero_lt_one h.n₂)
  have ht : 0 < c.t.val 0 := recip_pos (lt_trans zero_lt_one h.n₃)
  change 0 < c.dist.val 0 + 2*c.gap.val 0 + 3*c.s.val 0 + 3*c.t.val 0 ∧
    0 < c.dist.val 0 + c.gap.val 0 + 3*c.t.val 0
  constructor <;> positivity

private theorem combine {R : Type} [CommRing R] (e d : R)
    (b u v w x db du dv dw z : Vec R) :
    jet e (sub (add b (scale (e*e) db)) (scale (e*d) x))
      (add (add (add (scale d x) (add u (scale e du))) (add v (scale e dv)))
        (add w (scale e dw))) z =
    add (add b (scale e (add (add u v) w)))
      (scale (e*e) (add (add (add (add db du) dv) dw) z)) := by
  apply Prod.ext <;> simp only [jet, sub, add, scale] <;> ring

/-- Only evaluations of the actual launch and actual three stages
near the axial ray enter this hypothesis. No Taylor formula is supplied. -/
structure Rays (a b d : Stage A) (p : Vec A) (z : A) : Prop where
  na : a.n = c.n₁
  nb : b.n = c.n₂
  nd : d.n = c.n₃
  ga : a.ell = c.gap
  dd : d.ell = c.dist
  ua : a.U = c.tilt₁
  ub : b.U = c.tilt₂
  ud : d.U = c.tilt₃
  source : ∀ᶠ v in 𝓝 (0:T), Launch (ev v eps) (vec (ev v) c.origin)
    (vec (ev v) c.x) (vec (ev v) p) (ev v z)
  stages : ∀ᶠ v in 𝓝 (0:T), ValidTriple (stage (ev v) a) (stage (ev v) b) (stage (ev v) d)
    (ev v eps) (vec (ev v) p) (vec (ev v) c.x)

theorem expansion (h : c.Regular) {a b d : Stage A} {p : Vec A} {z : A}
    (ray : c.Rays a b d p z) :
    vec πj (d.next (b.next (a.next p))) =
      add (vec πj c.base) (scale (πj eps * πj eps) (vec πj c.correction)) := by
  have h1 : Amplitude (stage πj a) (vec πj c.U) (πj c.i) (πj c.l) := by
    constructor
    · change (πj a.n - 1) * πj c.l = 1
      rw [ray.na, ← map_one πj, ← map_sub, map_one]
      exact reciprocal (a:=c.n₁-1) (sub_pos.mpr h.n₁)
    · change vec πj a.U = _
      rw [ray.ua, tilt₁, vec_scale, map_mul]
  have h2 : Amplitude (stage πj b) (vec πj c.V) (πj c.j) (πj c.m) := by
    constructor
    · change (πj b.n - 1) * πj c.m = 1
      rw [ray.nb, ← map_one πj, ← map_sub, map_one]
      exact reciprocal (a:=c.n₂-1) (sub_pos.mpr h.n₂)
    · change vec πj b.U = _
      rw [ray.ub, tilt₂, vec_scale, map_mul]
  have h3 : Amplitude (stage πj d) (vec πj c.W) (πj c.k) (πj c.n) := by
    constructor
    · change (πj d.n - 1) * πj c.n = 1
      rw [ray.nd, ← map_one πj, ← map_sub, map_one]
      exact reciprocal (a:=c.n₃-1) (sub_pos.mpr h.n₃)
    · change vec πj d.U = _
      rw [ray.ud, tilt₃, vec_scale, map_mul]
  have q1 := reciprocal (c.levers h).1
  have q2 := reciprocal (c.levers h).2
  have q3 := reciprocal h.dist
  change πj c.L₁ * πj c.i = 1 at q1
  change πj c.L₂ * πj c.j = 1 at q2
  simp only [L₁, L₂, map_add, map_mul, map_ofNat] at q1 q2
  have main := normalized_triple (stage πj a) (stage πj b) (stage πj d)
    (vec πj c.origin) (vec πj c.x) (vec πj p) (vec πj c.U) (vec πj c.V) (vec πj c.W)
    (πj z) (πj eps) (πj c.r) (πj c.s) (πj c.t)
    (πj c.i) (πj c.j) (πj c.k) (πj c.l) (πj c.m) (πj c.n) nil3
    (project_launch ray.source) (project_triple ray.stages)
    (by change πj a.n * _ = _; rw [ray.na]; exact reciprocal (lt_trans zero_lt_one h.n₁))
    (by change πj b.n * _ = _; rw [ray.nb]; exact reciprocal (lt_trans zero_lt_one h.n₂))
    (by change πj d.n * _ = _; rw [ray.nd]; exact reciprocal (lt_trans zero_lt_one h.n₃))
    h1 h2 h3
    (by simp only [stage,ray.ga,ray.dd]; exact q1)
    (by simp only [stage,ray.ga,ray.dd]; exact q2)
    (by simp only [stage,ray.dd]; exact q3)
  dsimp only at main
  rw [vec_next, vec_next, vec_next, main]
  have alg := combine (πj eps) (πj c.drift) (vec πj (fixed c.b)) (vec πj (fixed c.u))
    (vec πj (fixed c.v)) (vec πj (fixed c.w)) (vec πj c.x) (vec πj c.db)
    (vec πj c.du) (vec πj c.dv) (vec πj c.dw) (vec πj c.quadratic)
  simp only [base, correction, quadratic, origin, drift, U, V, W, vec_add, vec_sub, vec_scale,
    vec_term, vec_zero, map_mul, map_add, map_ofNat, stage, ray.dd, ray.ga] at alg ⊢
  exact alg

def coord (axis : Bool) (y : Vec A) := if axis then y.2 else y.1

theorem screen_limit (h : c.Regular) {a b d : Stage A} {p : Vec A} {z : A}
    (ray : c.Rays a b d p z) (axis : Bool) :
    Tendsto (fun t => deriv (fun s => (coord axis (d.next (b.next (a.next p)))).val (t,s)) 0 / t^2)
      (𝓝[>] (0:ℝ)) (𝓝 (vertical (coord axis c.correction) 0)) := by
  have eq := c.expansion h ray
  cases axis
  · exact normalized_limit (b:=c.base.1) (fun _ _ => rfl) (congrArg Prod.fst eq)
  · exact normalized_limit (b:=c.base.2) (fun _ _ => rfl) (congrArg Prod.snd eq)

#print axioms expansion
#print axioms screen_limit
end Column
end Wedge.GermJet
