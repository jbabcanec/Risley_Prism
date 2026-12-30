import OpticalBridge
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Analytic.Constructions
import Mathlib.Analysis.Analytic.Linear
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Filter Topology

/-! One exact transmitted three-dimensional Snell stage.
The functions are total over the reals. Only their restrictions to
Strict describe admissible rays. The analytic results are local, and
impose no conditions at unsampled orientations. -/
noncomputable section
namespace Wedge.AnalyticOptics
open Wedge.Terminal Wedge.LastAxis

abbrev Plane := ℝ × ℝ

structure StageInput where
  p : Plane
  q : Plane
  u : Plane
  n : ℝ
  ell : ℝ

namespace StageInput
variable (a : StageInput)

def air := 1 - dot a.q a.q
def glass := a.n*a.n - dot a.q a.q
def H := Real.sqrt a.glass
def D := 1 + dot a.u a.u
def P := a.H - dot a.u a.q
def discr := a.P*a.P - a.D*(a.n*a.n-1)
def E := Real.sqrt a.discr
def Z := a.H - (a.P-a.E)/a.D
def Q := advance a.q (a.H-a.Z) a.u
def r := inside a.q a.H
def den := 1 - dot a.u a.r
def t := dot a.u (advance a.p 3 a.r) / a.den
def innerLength := 3 + a.t
def outerLength := a.ell - a.t
def exitPoint := advance a.p a.innerLength a.r
def y := advance a.exitPoint a.outerLength (inside a.Q a.Z)
def out := (a.y,a.Q)

def stage : Stage ℝ where
  p := a.p
  q := a.q
  u := a.u
  H := a.H
  Z := a.Z
  d := a.ell
  zeta := a.t

/-- Positive index and spacing, forward incidence in air and glass,
entry on the physical side, strict transmission, forward outgoing
propagation, and both positive flight intervals. No positivity of
the *tilted height* t itself is required. -/
structure Strict : Prop where
  index : 0 < a.n
  spacing : 0 < a.ell
  incident : 0 < a.air
  inside : 0 < a.glass
  entry : 0 < a.P
  transmitted : 0 < a.discr
  forward : 0 < a.Z
  interior : 0 < a.innerLength
  exterior : 0 < a.outerLength

theorem Dpos : 0 < a.D := by
  change 0 < 1 + (a.u.1*a.u.1 + a.u.2*a.u.2)
  nlinarith [sq_nonneg a.u.1,sq_nonneg a.u.2]

theorem Hpos (v : a.Strict) : 0 < a.H := Real.sqrt_pos.2 v.inside
theorem Epos (v : a.Strict) : 0 < a.E := Real.sqrt_pos.2 v.transmitted

theorem Hsquare (v : a.Strict) : a.H*a.H = a.n*a.n - dot a.q a.q := by
  rw [← pow_two]
  exact Real.sq_sqrt v.inside.le

theorem Esquare (v : a.Strict) : a.E*a.E = a.P*a.P - a.D*(a.n*a.n-1) := by
  rw [← pow_two]
  exact Real.sq_sqrt v.transmitted.le

theorem denpos (v : a.Strict) : 0 < a.den := by
  have e : a.den = a.P/a.H := by
    change 1-(a.u.1*(a.q.1/a.H)+a.u.2*(a.q.2/a.H)) =
      (a.H-(a.u.1*a.q.1+a.u.2*a.q.2))/a.H
    rw [sub_div, div_self (a.Hpos v).ne', add_div, mul_div_assoc, mul_div_assoc]
  rw [e]
  exact div_pos v.entry (a.Hpos v)

theorem intersection_eq (v : a.Strict) : intersection a.p a.r a.u a.t := by
  have e : a.t*a.den = dot a.u (advance a.p 3 a.r) :=
    div_mul_cancel₀ _ (a.denpos v).ne'
  unfold intersection
  simp only [den, advance, dot] at e ⊢
  linarith only [e]

theorem stageValid (v : a.Strict) : a.stage.Valid :=
  ⟨(a.Hpos v).ne',v.forward.ne',(a.denpos v).ne',a.intersection_eq v⟩

theorem stageY : a.stage.y = a.y := rfl

/-- The formula for Z satisfies the transmitted quadratic, with the
outgoing axial component oriented by the positive E. -/
theorem snell (v : a.Strict) :
    dot a.Q a.Q + a.Z*a.Z = 1 ∧ a.Z - dot a.u a.Q = a.E := by
  have e : (a.H-a.Z)*a.D = a.P-a.E := by
    rw [Z, sub_sub_cancel, div_mul_cancel₀ _ a.Dpos.ne']
  have poly : a.D*(a.H-a.Z)*(a.H-a.Z) - 2*a.P*(a.H-a.Z) + (a.n*a.n-1) = 0 := by
    apply mul_left_cancel₀ a.Dpos.ne'
    have q := a.Esquare v
    have aux : a.D*((a.H-a.Z)*a.D) = a.D*(a.P-a.E) := by rw [e]
    calc
      _ = ((a.H-a.Z)*a.D)*((a.H-a.Z)*a.D) -
           2*a.P*((a.H-a.Z)*a.D) + a.D*(a.n*a.n-1) := by ring
      _ = _ := by rw [e]; linarith only [q]
  have h := a.Hsquare v
  simp only [Q, D, P, advance, dot] at e poly h ⊢
  constructor
  · linarith only [poly,h]
  · linarith only [e]

theorem outgoing (v : a.Strict) : 0 < 1 - dot a.Q a.Q := by
  have h := (a.snell v).1
  linarith only [h, mul_pos v.forward v.forward]

end StageInput

variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X]
    {x : X}

private theorem scalarConst (c : ℝ) : AnalyticAt ℝ (fun _ : X => c) x := analyticAt_const

/-- The positive square root is locally exp(log(f)/2) over any real
normed input space. The equality is used only on a neighborhood of x. -/
theorem sqrtAnalytic {f : X → ℝ} (h : AnalyticAt ℝ f x) (p : 0 < f x) :
    AnalyticAt ℝ (fun y => Real.sqrt (f y)) x := by
  have ha := ((analyticAt_log p).comp h).mul (scalarConst (1/2))
  apply ha.rexp.congr
  filter_upwards [continuousAt_const.eventually_lt h.continuousAt p] with y hy
  change Real.exp (Real.log (f y) * (1/2)) = Real.sqrt (f y)
  rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hy]

private theorem first {p : X → Plane} (h : AnalyticAt ℝ p x) :
    AnalyticAt ℝ (fun y => (p y).1) x :=
  (analyticAt_fst (𝕜 := ℝ) (p := p x)).comp h

private theorem second {p : X → Plane} (h : AnalyticAt ℝ p x) :
    AnalyticAt ℝ (fun y => (p y).2) x :=
  (analyticAt_snd (𝕜 := ℝ) (p := p x)).comp h

theorem dotAnalytic {p q : X → Plane} (hp : AnalyticAt ℝ p x) (hq : AnalyticAt ℝ q x) :
    AnalyticAt ℝ (fun y => dot (p y) (q y)) x :=
  ((first hp).mul (first hq)).add ((second hp).mul (second hq))

theorem advanceAnalytic {p q : X → Plane} {f : X → ℝ}
    (hp : AnalyticAt ℝ p x) (hf : AnalyticAt ℝ f x) (hq : AnalyticAt ℝ q x) :
    AnalyticAt ℝ (fun y => advance (p y) (f y) (q y)) x :=
  ((first hp).add (hf.mul (first hq))).prod ((second hp).add (hf.mul (second hq)))

theorem insideAnalytic {q : X → Plane} {f : X → ℝ}
    (hq : AnalyticAt ℝ q x) (hf : AnalyticAt ℝ f x) (nz : f x ≠ 0) :
    AnalyticAt ℝ (fun y => inside (q y) (f y)) x :=
  ((first hq).div hf nz).prod ((second hq).div hf nz)

private theorem posNear {f : X → ℝ} (h : AnalyticAt ℝ f x) (p : 0 < f x) :
    ∀ᶠ y in 𝓝 x, 0 < f y :=
  continuousAt_const.eventually_lt h.continuousAt p

namespace StageInput
variable {a : X → StageInput}

structure Inputs (a : X → StageInput) (x : X) : Prop where
  p : AnalyticAt ℝ (fun y => (a y).p) x
  q : AnalyticAt ℝ (fun y => (a y).q) x
  u : AnalyticAt ℝ (fun y => (a y).u) x
  n : AnalyticAt ℝ (fun y => (a y).n) x
  ell : AnalyticAt ℝ (fun y => (a y).ell) x

structure Components (a : X → StageInput) (x : X) : Prop where
  H : AnalyticAt ℝ (fun y => (a y).H) x
  D : AnalyticAt ℝ (fun y => (a y).D) x
  P : AnalyticAt ℝ (fun y => (a y).P) x
  E : AnalyticAt ℝ (fun y => (a y).E) x
  Z : AnalyticAt ℝ (fun y => (a y).Z) x
  Q : AnalyticAt ℝ (fun y => (a y).Q) x
  r : AnalyticAt ℝ (fun y => (a y).r) x
  den : AnalyticAt ℝ (fun y => (a y).den) x
  t : AnalyticAt ℝ (fun y => (a y).t) x
  exit : AnalyticAt ℝ (fun y => (a y).exitPoint) x
  slope : AnalyticAt ℝ (fun y => inside (a y).Q (a y).Z) x
  spot : AnalyticAt ℝ (fun y => (a y).y) x
  output : AnalyticAt ℝ (fun y => (a y).out) x
  nearby : ∀ᶠ y in 𝓝 x, (a y).Strict

/-- The actual traced point and transverse air momentum are jointly
analytic, and strict admissibility persists on a neighborhood. -/
theorem components (h : Inputs a x) (v : (a x).Strict) : Components a x := by
  have h₁ := scalarConst (x := x) 1
  have h₃ := scalarConst (x := x) 3
  have hq := dotAnalytic h.q h.q
  have hn := h.n.mul h.n
  have ha : AnalyticAt ℝ (fun y => (a y).air) x := h₁.sub hq
  have hg : AnalyticAt ℝ (fun y => (a y).glass) x := hn.sub hq
  have hh : AnalyticAt ℝ (fun y => (a y).H) x := sqrtAnalytic hg v.inside
  have hd : AnalyticAt ℝ (fun y => (a y).D) x := h₁.add (dotAnalytic h.u h.u)
  have hp : AnalyticAt ℝ (fun y => (a y).P) x := hh.sub (dotAnalytic h.u h.q)
  have hc : AnalyticAt ℝ (fun y => (a y).discr) x := (hp.mul hp).sub (hd.mul (hn.sub h₁))
  have he : AnalyticAt ℝ (fun y => (a y).E) x := sqrtAnalytic hc v.transmitted
  have hz : AnalyticAt ℝ (fun y => (a y).Z) x :=
    hh.sub ((hp.sub he).div hd (a x).Dpos.ne')
  have ho : AnalyticAt ℝ (fun y => (a y).Q) x := advanceAnalytic h.q (hh.sub hz) h.u
  have hr : AnalyticAt ℝ (fun y => (a y).r) x := insideAnalytic h.q hh ((a x).Hpos v).ne'
  have hf : AnalyticAt ℝ (fun y => (a y).den) x := h₁.sub (dotAnalytic h.u hr)
  have ht : AnalyticAt ℝ (fun y => (a y).t) x :=
    (dotAnalytic h.u (advanceAnalytic h.p h₃ hr)).div hf ((a x).denpos v).ne'
  have hi : AnalyticAt ℝ (fun y => (a y).innerLength) x := h₃.add ht
  have hl : AnalyticAt ℝ (fun y => (a y).outerLength) x := h.ell.sub ht
  have exit := advanceAnalytic h.p hi hr
  have slope := insideAnalytic ho hz v.forward.ne'
  have spot := advanceAnalytic exit hl slope
  refine ⟨hh,hd,hp,he,hz,ho,hr,hf,ht,exit,slope,spot,spot.prod ho,?_⟩
  · filter_upwards [posNear h.n v.index, posNear h.ell v.spacing, posNear ha v.incident,
      posNear hg v.inside, posNear hp v.entry, posNear hc v.transmitted,
      posNear hz v.forward, posNear hi v.interior, posNear hl v.exterior]
      with y s₁ s₂ s₃ s₄ s₅ s₆ s₇ s₈ s₉
    exact ⟨s₁,s₂,s₃,s₄,s₅,s₆,s₇,s₈,s₉⟩

theorem stageAnalytic (h : Inputs a x) (v : (a x).Strict) :
    AnalyticAt ℝ (fun y => (a y).out) x ∧ ∀ᶠ y in 𝓝 x, (a y).Strict :=
  ⟨(components h v).output, (components h v).nearby⟩

theorem stageOpen (h : ∀ x, (a x).Strict → Inputs a x) :
    IsOpen {x | (a x).Strict} :=
  isOpen_iff_mem_nhds.mpr fun x hv => (stageAnalytic (h x hv) hv).2

/-- At zero face slope the element is a plate of thickness 3,
irrespective of the entrance point, index or distance. -/
theorem flatAxial (p : Plane) (n ell : ℝ) (hn : 0 < n) (hd : 0 < ell) :
    let a : StageInput := ⟨p, (0,0), (0,0), n, ell⟩
    a.Strict ∧ a.out = (p,(0,0)) := by
  let a : StageInput := ⟨p, (0,0), (0,0), n, ell⟩
  change a.Strict ∧ a.out = (p,(0,0))
  have hg : a.glass = n*n := by simp [a, glass, dot]
  have hh : a.H = n := by rw [H, hg, ← pow_two, Real.sqrt_sq hn.le]
  have hp : a.P = n := by rw [P, hh]; simp [a,dot]
  have d : a.D = 1 := by simp [a,D,dot]
  have hc : a.discr = 1 := by
    rw [discr, hp, d]
    change n*n - 1*(n*n - 1) = 1
    ring
  have he : a.E = 1 := by rw [E,hc,Real.sqrt_one]
  have hz : a.Z = 1 := by rw [Z,hh,hp,he,d]; ring
  have ht : a.t = 0 := by simp [a,t,dot]
  refine ⟨⟨hn,hd,?_,?_,?_,?_,?_,?_,?_⟩,?_⟩
  · simp [air,a,dot]
  · rw [hg]; exact mul_pos hn hn
  · rw [hp]; exact hn
  · rw [hc]; exact zero_lt_one
  · rw [hz]; exact zero_lt_one
  · rw [innerLength,ht]; linarith
  · rw [outerLength,ht,sub_zero]; exact hd
  · simp [out,y,exitPoint,innerLength,outerLength,Q,r,advance,inside,a]

end StageInput

/-- A single exposure in the physical order. The entrance point p
already includes the flight from the launch plane. -/
structure Scanner where
  p : Plane
  q : Plane
  u₁ : Plane
  u₂ : Plane
  u₃ : Plane
  n₁ : ℝ
  n₂ : ℝ
  n₃ : ℝ
  g : ℝ
  d : ℝ

namespace Scanner
variable (s : Scanner)

def one : StageInput := ⟨s.p,s.q,s.u₁,s.n₁,s.g⟩
def two : StageInput := ⟨s.one.y,s.one.Q,s.u₂,s.n₂,s.g⟩
def three : StageInput := ⟨s.two.y,s.two.Q,s.u₃,s.n₃,s.d⟩
def screen := s.three.y
def out := s.three.out

structure Strict : Prop where
  v₁ : s.one.Strict
  v₂ : s.two.Strict
  v₃ : s.three.Strict

variable {s : X → Scanner}

structure Inputs (s : X → Scanner) (x : X) : Prop where
  p : AnalyticAt ℝ (fun y => (s y).p) x
  q : AnalyticAt ℝ (fun y => (s y).q) x
  u₁ : AnalyticAt ℝ (fun y => (s y).u₁) x
  u₂ : AnalyticAt ℝ (fun y => (s y).u₂) x
  u₃ : AnalyticAt ℝ (fun y => (s y).u₃) x
  n₁ : AnalyticAt ℝ (fun y => (s y).n₁) x
  n₂ : AnalyticAt ℝ (fun y => (s y).n₂) x
  n₃ : AnalyticAt ℝ (fun y => (s y).n₃) x
  g : AnalyticAt ℝ (fun y => (s y).g) x
  d : AnalyticAt ℝ (fun y => (s y).d) x

private theorem fstOut {a : X → StageInput}
    (h : AnalyticAt ℝ (fun y => (a y).out) x) :
    AnalyticAt ℝ (fun y => (a y).y) x :=
  (analyticAt_fst (𝕜 := ℝ) (p := (a x).out)).comp (f := fun y => (a y).out) h

private theorem sndOut {a : X → StageInput}
    (h : AnalyticAt ℝ (fun y => (a y).out) x) :
    AnalyticAt ℝ (fun y => (a y).Q) x :=
  (analyticAt_snd (𝕜 := ℝ) (p := (a x).out)).comp (f := fun y => (a y).out) h

/-- Propagate analytic dependence and all strict inequalities through
three stages. Both gaps are definitionally the same g. -/
theorem tripleAnalytic (h : Inputs s x) (v : (s x).Strict) :
    AnalyticAt ℝ (fun y => (s y).out) x ∧
    ∀ᶠ y in 𝓝 x, (s y).Strict := by
  have h₁ : StageInput.Inputs (fun y => (s y).one) x := ⟨h.p,h.q,h.u₁,h.n₁,h.g⟩
  obtain ⟨a₁,e₁⟩ := StageInput.stageAnalytic h₁ v.v₁
  have h₂ : StageInput.Inputs (fun y => (s y).two) x :=
    ⟨fstOut a₁, sndOut a₁, h.u₂,h.n₂,h.g⟩
  obtain ⟨a₂,e₂⟩ := StageInput.stageAnalytic h₂ v.v₂
  have h₃ : StageInput.Inputs (fun y => (s y).three) x :=
    ⟨fstOut a₂, sndOut a₂, h.u₃,h.n₃,h.d⟩
  obtain ⟨a₃,e₃⟩ := StageInput.stageAnalytic h₃ v.v₃
  refine ⟨a₃,?_⟩
  filter_upwards [e₁,e₂,e₃] with y r₁ r₂ r₃
  exact ⟨r₁,r₂,r₃⟩

theorem screenAnalytic (h : Inputs s x) (v : (s x).Strict) :
    AnalyticAt ℝ (fun y => (s y).screen) x :=
  fstOut (a := fun y => (s y).three) (tripleAnalytic h v).1

theorem strictOpen (h : ∀ x, (s x).Strict → Inputs s x) :
    IsOpen {x | (s x).Strict} :=
  isOpen_iff_mem_nhds.mpr fun x hv => (tripleAnalytic (h x hv) hv).2

/-- The generic formulation also gives analyticity relative to any
input chart whose domain is open. -/
theorem onDomain {U : Set X} (hU : IsOpen U) (h : ∀ x ∈ U, Inputs s x) :
    IsOpen {x | x ∈ U ∧ (s x).Strict} ∧
    AnalyticOnNhd ℝ (fun y => (s y).screen) {x | x ∈ U ∧ (s x).Strict} := by
  constructor
  · apply isOpen_iff_mem_nhds.mpr
    intro x hx
    exact inter_mem (hU.mem_nhds hx.1) (tripleAnalytic (h x hx.1) hx.2).2
  · exact fun x hx => screenAnalytic (h x hx.1) hx.2

/-- Three flat plates are admissible at every point of an axial beam,
for every positive index, shared gap and detector distance. -/
theorem flatAxial (p : Plane) (n₁ n₂ n₃ g d : ℝ)
    (h₁ : 0 < n₁) (h₂ : 0 < n₂) (h₃ : 0 < n₃)
    (hg : 0 < g) (hd : 0 < d) :
    let a : Scanner := ⟨p,(0,0),(0,0),(0,0),(0,0),n₁,n₂,n₃,g,d⟩
    a.Strict ∧ a.out = (p,(0,0)) := by
  let a : Scanner := ⟨p,(0,0),(0,0),(0,0),(0,0),n₁,n₂,n₃,g,d⟩
  change a.Strict ∧ a.out = (p,(0,0))
  obtain ⟨v₁,z₁⟩ : a.one.Strict ∧ a.one.out = (p,(0,0)) :=
    StageInput.flatAxial p n₁ g h₁ hg
  have eq₂ : a.two = ⟨p,(0,0),(0,0),n₂,g⟩ := by
    have hp : a.one.y = p := congrArg Prod.fst z₁
    have hq : a.one.Q = (0,0) := congrArg Prod.snd z₁
    rw [two,hp,hq]
  obtain ⟨v₂,z₂⟩ : a.two.Strict ∧ a.two.out = (p,(0,0)) := by
    rw [eq₂]; exact StageInput.flatAxial p n₂ g h₂ hg
  have eq₃ : a.three = ⟨p,(0,0),(0,0),n₃,d⟩ := by
    have hp : a.two.y = p := congrArg Prod.fst z₂
    have hq : a.two.Q = (0,0) := congrArg Prod.snd z₂
    rw [three,hp,hq]
  obtain ⟨v₃,z₃⟩ : a.three.Strict ∧ a.three.out = (p,(0,0)) := by
    rw [eq₃]; exact StageInput.flatAxial p n₃ d h₃ hd
  exact ⟨⟨v₁,v₂,v₃⟩,z₃⟩

end Scanner
#print axioms StageInput.snell
#print axioms StageInput.stageValid
#print axioms StageInput.components
#print axioms StageInput.stageAnalytic
#print axioms Scanner.tripleAnalytic
#print axioms Scanner.onDomain
#print axioms Scanner.flatAxial

end Wedge.AnalyticOptics
end

