import AnalyticStage
import GermRay

/-! Lift the exact scanner through the real analytic ring at the flat,
axial point. No intermediate stage is supplied as a hypothesis. -/
open Filter Topology
noncomputable section
namespace Wedge.GermJet
open Wedge.Jet Wedge.AnalyticOptics
set_option maxHeartbeats 950000

def family (p x U₁ U₂ U₃ : Vec A) (n₁ n₂ n₃ g d : A) (v : T) : Scanner where
  p := vec (ev v) p
  q := scale (ev v eps) (vec (ev v) x)
  u₁ := scale (ev v eps) (vec (ev v) U₁)
  u₂ := scale (ev v eps) (vec (ev v) U₂)
  u₃ := scale (ev v eps) (vec (ev v) U₃)
  n₁ := ev v n₁
  n₂ := ev v n₂
  n₃ := ev v n₃
  g := ev v g
  d := ev v d

private theorem planeAna (p : Vec A) :
    AnalyticAt ℝ (fun v => vec (ev v) p) 0 :=
  (analytic p.1).prod (analytic p.2)

private theorem scaleAna (p : Vec A) :
    AnalyticAt ℝ (fun v => scale (ev v eps) (vec (ev v) p)) 0 :=
  ((analytic eps).mul (analytic p.1)).prod ((analytic eps).mul (analytic p.2))

theorem familyInputs (p x U₁ U₂ U₃ : Vec A) (n₁ n₂ n₃ g d : A) :
    Scanner.Inputs (family p x U₁ U₂ U₃ n₁ n₂ n₃ g d) 0 :=
  ⟨planeAna p,scaleAna x,scaleAna U₁,scaleAna U₂,scaleAna U₃,
    analytic n₁,analytic n₂,analytic n₃,analytic g,analytic d⟩

theorem familyStrict (p x U₁ U₂ U₃ : Vec A) (n₁ n₂ n₃ g d : A)
    (hn₁ : 0 < ev 0 n₁) (hn₂ : 0 < ev 0 n₂) (hn₃ : 0 < ev 0 n₃)
    (hg : 0 < ev 0 g) (hd : 0 < ev 0 d) :
    (family p x U₁ U₂ U₃ n₁ n₂ n₃ g d 0).Strict := by
  have e0 : ev 0 eps = 0 := rfl
  have zero (y : Vec ℝ) : scale (0:ℝ) y = (0,0) := by simp [scale]
  simp only [family,e0,zero]
  exact (Scanner.flatAxial (vec (ev 0) p) _ _ _ _ _ hn₁ hn₂ hn₃ hg hd).1

/-- Stage with its slope divided by the common small parameter.
All ray quantities are defined even before the guard checks. -/
def packet (a : StageInput) (U : Vec ℝ) : Stage ℝ :=
  ⟨a.n,a.ell,U,a.H,a.Z,a.r,Wedge.Terminal.inside a.Q a.Z,a.t⟩

theorem packetMomentum {a : StageInput} {e : ℝ} {U : Vec ℝ}
    (s : a.u = scale e U) : (packet a U).exitQ e a.q = a.Q := by
  change add a.q (scale ((a.H-a.Z)*e) U) = Wedge.Terminal.advance a.q (a.H-a.Z) a.u
  rw [s]
  apply Prod.ext <;> simp only [add,scale,Wedge.Terminal.advance] <;> ring

theorem packetPoint (a : StageInput) (U : Vec ℝ) : (packet a U).next a.p = a.y := rfl

private theorem positiveUnit {a : ℝ} (h : 0 < a) : UnitAt a := ⟨a⁻¹,mul_inv_cancel₀ h.ne'⟩

private theorem scaledSlope (q : Plane) {H : ℝ} (h : 0 < H) :
    scale H (Wedge.Terminal.inside q H) = q := by
  apply Prod.ext <;> simp only [scale,Wedge.Terminal.inside,mul_div_cancel₀ _ h.ne']

theorem packetValid {a : StageInput} {e : ℝ} {U : Vec ℝ}
    (va : a.Strict) (s : a.u = scale e U) : (packet a U).Valid e a.p a.q := by
  refine ⟨a.Hsquare va,?_,scaledSlope a.q (a.Hpos va),?_,?_,
      positiveUnit (a.Hpos va),positiveUnit va.forward,
      positiveUnit (add_pos (a.Hpos va) va.index),
      positiveUnit (add_pos va.forward zero_lt_one)⟩
  · rw [packetMomentum s]
    change a.Z*a.Z = 1 - Wedge.Terminal.dot a.Q a.Q
    linarith only [(a.snell va).1]
  · rw [packetMomentum s]
    exact scaledSlope a.Q va.forward
  · have hit := a.intersection_eq va
    change a.t = Wedge.Terminal.dot a.u a.exitPoint at hit
    change a.t = e * dot U a.exitPoint
    rw [hit,s]
    unfold Wedge.Terminal.dot scale dot
    ring

/-- Package an analytic plane into two elements of the ring. -/
private def pairLift {f : T → Plane} (h : AnalyticAt ℝ f 0) : Vec A :=
  (⟨fun v => (f v).1,(analyticAt_fst (𝕜 := ℝ) (p := f 0)).comp (f := f) h⟩,
   ⟨fun v => (f v).2,(analyticAt_snd (𝕜 := ℝ) (p := f 0)).comp (f := f) h⟩)

def pack {a : T → StageInput} (n ell : A) (U : Vec A) (h : StageInput.Components a 0) :
    Stage A :=
  ⟨n,ell,U,⟨fun v => (a v).H,h.H⟩,⟨fun v => (a v).Z,h.Z⟩,pairLift h.r,pairLift h.slope,
    ⟨fun v => (a v).t,h.t⟩⟩

theorem packEval {a : T → StageInput} (n ell : A) (U : Vec A)
    (h : StageInput.Components a 0)
    (hn : ∀ v, ev v n = (a v).n) (hl : ∀ v, ev v ell = (a v).ell) (v : T) :
    stage (ev v) (pack n ell U h) = packet (a v) (vec (ev v) U) := by
  simp only [stage,pack,hn v,hl v]
  rfl
theorem allComponents {s : T → Scanner} (h : Scanner.Inputs s 0) (p : (s 0).Strict) :
    StageInput.Components (fun v => (s v).one) 0 ∧
    StageInput.Components (fun v => (s v).two) 0 ∧
    StageInput.Components (fun v => (s v).three) 0 := by
  have h₁ : StageInput.Inputs (fun v => (s v).one) 0 := ⟨h.p,h.q,h.u₁,h.n₁,h.g⟩
  have a := StageInput.components h₁ p.v₁
  have h₂ : StageInput.Inputs (fun v => (s v).two) 0 :=
    ⟨a.spot,a.Q,h.u₂,h.n₂,h.g⟩
  have b := StageInput.components h₂ p.v₂
  have h₃ : StageInput.Inputs (fun v => (s v).three) 0 :=
    ⟨b.spot,b.Q,h.u₃,h.n₃,h.d⟩
  exact ⟨a,b,StageInput.components h₃ p.v₃⟩

theorem packetTriple {s : Scanner} {e : ℝ} {x U₁ U₂ U₃ : Vec ℝ}
    (p : s.Strict) (q : s.q = scale e x)
    (u₁ : s.u₁ = scale e U₁) (u₂ : s.u₂ = scale e U₂) (u₃ : s.u₃ = scale e U₃) :
    ValidTriple (packet s.one U₁) (packet s.two U₂) (packet s.three U₃) e s.p x := by
  have q₁ : (packet s.one U₁).exitQ e (scale e x) = s.one.Q := by
    rw [← q]; exact packetMomentum (a := s.one) u₁
  have q₂ : (packet s.two U₂).exitQ e s.one.Q = s.two.Q :=
    packetMomentum (a := s.two) u₂
  refine ⟨rfl, ?_, ?_, ?_⟩
  · rw [← q]; exact packetValid p.v₁ u₁
  · rw [q₁]; exact packetValid p.v₂ u₂
  · rw [q₁,q₂]; exact packetValid p.v₃ u₃

/-- Concrete analytic witnesses for all stage quantities. Only positivity
of the input indices and spacings at the base point is required.
The validity relation is local. Equality of the two total screen
expressions is pointwise and includes all values in that neighborhood. -/
theorem realStages (p x U₁ U₂ U₃ : Vec A) (n₁ n₂ n₃ g d : A)
    (hn₁ : 0 < ev 0 n₁) (hn₂ : 0 < ev 0 n₂) (hn₃ : 0 < ev 0 n₃)
    (hg : 0 < ev 0 g) (hd : 0 < ev 0 d) :
    ∃ a b c : Stage A,
      a.U = U₁ ∧ b.U = U₂ ∧ c.U = U₃ ∧
      a.n = n₁ ∧ b.n = n₂ ∧ c.n = n₃ ∧
      a.ell = g ∧ b.ell = g ∧ c.ell = d ∧
      (∀ᶠ v in 𝓝 (0:T), ValidTriple (stage (ev v) a) (stage (ev v) b) (stage (ev v) c)
        (ev v eps) (vec (ev v) p) (vec (ev v) x)) ∧
      ∀ v, vec (ev v) (c.next (b.next (a.next p))) =
        (family p x U₁ U₂ U₃ n₁ n₂ n₃ g d v).screen := by
  let s := family p x U₁ U₂ U₃ n₁ n₂ n₃ g d
  have inputs := familyInputs p x U₁ U₂ U₃ n₁ n₂ n₃ g d
  have strict := familyStrict p x U₁ U₂ U₃ n₁ n₂ n₃ g d hn₁ hn₂ hn₃ hg hd
  obtain ⟨a₁,a₂,a₃⟩ := allComponents inputs strict
  let a := pack n₁ g U₁ a₁
  let b := pack n₂ g U₂ a₂
  let c := pack n₃ d U₃ a₃
  have ea (v : T) : stage (ev v) a = packet (s v).one (vec (ev v) U₁) :=
    packEval _ _ _ a₁ (fun _ => rfl) (fun _ => rfl) v
  have eb (v : T) : stage (ev v) b = packet (s v).two (vec (ev v) U₂) :=
    packEval _ _ _ a₂ (fun _ => rfl) (fun _ => rfl) v
  have ec (v : T) : stage (ev v) c = packet (s v).three (vec (ev v) U₃) :=
    packEval _ _ _ a₃ (fun _ => rfl) (fun _ => rfl) v
  refine ⟨a,b,c,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,?_,?_⟩
  · filter_upwards [(Scanner.tripleAnalytic inputs strict).2] with v hv
    rw [ea v,eb v,ec v]
    exact packetTriple (s := s v) hv rfl rfl rfl rfl
  · intro v
    rw [vec_next,vec_next,vec_next,ea v,eb v,ec v]
    rfl


/-- The incident air ray at the first entrance is formed from a source
six axial units earlier. Only the two components of momentum are scaled
by epsilon. -/
def sourceQ (x : Vec A) (v : T) := scale (ev v eps) (vec (ev v) x)
def sourceRadicand (x : Vec A) (v : T) := 1 - dot (sourceQ x v) (sourceQ x v)

private theorem sourceRadicandAt (x : Vec A) : 0 < sourceRadicand x 0 := by
  have hn : ev 0 eps = 0 := rfl
  simp [sourceRadicand, sourceQ, dot, scale, hn]

private theorem sourceAna (x : Vec A) : AnalyticAt ℝ (sourceRadicand x) 0 := by
  have h : AnalyticAt ℝ (sourceQ x) 0 := scaleAna x
  have k : AnalyticAt ℝ (fun _ : T => (1:ℝ)) 0 := analyticAt_const
  exact k.sub (dotAnalytic h h)

def sourceZ (x : Vec A) : A :=
  ⟨fun v => Real.sqrt (sourceRadicand x v), sqrtAnalytic (sourceAna x) (sourceRadicandAt x)⟩

def entrancePoint (b x : Vec A) : Vec A :=
  pairLift (f := fun v => Wedge.Terminal.advance (vec (ev v) b) 6
    (Wedge.Terminal.inside (sourceQ x v) (ev v (sourceZ x))))
    (advanceAnalytic (planeAna b) (analyticAt_const (v := (6:ℝ)))
      (insideAnalytic (scaleAna x) (analytic (sourceZ x))
        (Real.sqrt_pos.2 (sourceRadicandAt x)).ne'))

theorem entranceFormula (b x : Vec A) (v : T) :
    vec (ev v) (entrancePoint b x) = Wedge.Terminal.advance (vec (ev v) b) 6
      (Wedge.Terminal.inside (sourceQ x v) (Real.sqrt (sourceRadicand x v))) := rfl

private theorem sourceIdentity (q b : Plane) {z : ℝ} (pos : 0 < z) :
    scale z (sub (Wedge.Terminal.advance b 6 (Wedge.Terminal.inside q z)) b)
      = scale 6 q := by
  have coord (x y : ℝ) : z*(x+6*(y/z)-x) = 6*y := by
    rw [add_sub_cancel_left, mul_left_comm, mul_div_cancel₀ _ pos.ne']
  exact Prod.ext (coord b.1 q.1) (coord b.2 q.2)

theorem realLaunch (b x : Vec A) :
    ∀ᶠ v in 𝓝 (0:T), Launch (ev v eps) (vec (ev v) b) (vec (ev v) x)
      (vec (ev v) (entrancePoint b x)) (ev v (sourceZ x)) := by
  have near : ∀ᶠ v in 𝓝 (0:T), 0 < sourceRadicand x v :=
    continuousAt_const.eventually_lt (sourceAna x).continuousAt (sourceRadicandAt x)
  filter_upwards [near] with v hv
  have hz : 0 < ev v (sourceZ x) := Real.sqrt_pos.2 hv
  refine ⟨?_,positiveUnit (add_pos hz zero_lt_one),positiveUnit hz,?_⟩
  · rw [← pow_two]
    exact Real.sq_sqrt hv.le
  · exact sourceIdentity (sourceQ x v) (vec (ev v) b) hz

#print axioms realLaunch

#print axioms familyStrict
#print axioms packetValid
#print axioms packetTriple
#print axioms realStages
end Wedge.GermJet
end

