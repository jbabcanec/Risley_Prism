import PhysicalReadout
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Real

/-! Real-valued physical readout. Wedge, phase and beam angles use radians.
Shaft speeds use revolutions per second. The first sample is at zero,
the second at 1/20 second. The choice of representative for a December
phase is [0,2π). All optical invariants are for ordered prisms. -/
namespace Wedge.Readout.RealClock

noncomputable section

def circle (θ : ℝ) : Plane ℝ := (cos θ, sin θ)
def stepAngle (N : ℝ) := 2 * π * N / 20
def clock (N : ℝ) := circle (stepAngle N)

def speedOK (N : ℝ) := -(7/2) ≤ N ∧ N ≤ 7/2
def beamOK (x : ℝ) := x ∈ Set.Ioo (-(π/2)) (π/2)
def narrow (x : ℝ) := -(π/10) ≤ x ∧ x ≤ π/10
def nonnegative (x : ℝ) := 0 ≤ x ∧ x ≤ π/10
def full (x : ℝ) := 0 ≤ x ∧ x < 2*π

theorem unitCircle (x : ℝ) : inner (circle x) (circle x) = 1 := by
  change cos x * cos x + sin x * sin x = 1
  rw [add_comm, ← pow_two, ← pow_two, sin_sq_add_cos_sq]

theorem circleInjective {x y : ℝ} (lo : -(2*π) < x-y) (hi : x-y < 2*π)
    (h : circle x = circle y) : x = y := by
  have c : cos x = cos y := congrArg Prod.fst h
  have s : sin x = sin y := congrArg Prod.snd h
  apply sub_eq_zero.mp
  apply (Real.cos_eq_one_iff_of_lt_of_lt lo hi).mp
  rw [Real.cos_sub, c, s, add_comm, ← pow_two, ← pow_two, sin_sq_add_cos_sq]

theorem fullInjective {x y : ℝ} (hx : full x) (hy : full y)
    (h : circle x = circle y) : x = y := by
  apply circleInjective _ _ h
  · linarith only [hx.1,hy.2]
  · linarith only [hx.2,hy.1]

theorem narrowInjective {x y : ℝ} (hx : narrow x) (hy : narrow y)
    (h : circle x = circle y) : x = y := by
  apply circleInjective _ _ h
  · linarith only [hx.1,hy.2,Real.pi_pos]
  · linarith only [hx.2,hy.1,Real.pi_pos]

/-- For any two speeds less than 20 Hz apart, equal step rotations
determine equal shaft speeds. The excluded distance 20 is sharp. -/
theorem clockWindow {x y : ℝ} (lo : -20 < x-y) (hi : x-y < 20)
    (h : clock x = clock y) : x = y := by
  have h₁ : -(2*π) < stepAngle x - stepAngle y := by
    unfold stepAngle
    linarith only [mul_lt_mul_of_pos_left lo Real.pi_pos]
  have h₂ : stepAngle x - stepAngle y < 2*π := by
    unfold stepAngle
    linarith only [mul_lt_mul_of_pos_left hi Real.pi_pos]
  have eq := circleInjective h₁ h₂ h
  unfold stepAngle at eq
  have hz : 2*π ≠ 0 := ne_of_gt (by linarith only [Real.pi_pos])
  apply mul_left_cancel₀ hz
  linarith only [eq]

theorem clockInjective {x y : ℝ} (hx : speedOK x) (hy : speedOK y)
    (h : clock x = clock y) : x = y := by
  apply clockWindow _ _ h
  · linarith only [hx.1,hy.2]
  · linarith only [hx.2,hy.1]

theorem narrowInside {x : ℝ} (h : narrow x) : beamOK x := by
  constructor
  · linarith only [h.1,Real.pi_pos]
  · linarith only [h.2,Real.pi_pos]

theorem nonnegativeInside {x : ℝ} (h : nonnegative x) : beamOK x := by
  constructor
  · linarith only [h.1,Real.pi_pos]
  · linarith only [h.2,Real.pi_pos]

theorem beamInjective {x y : ℝ} (hx : beamOK x) (hy : beamOK y)
    (h : Real.tan x = Real.tan y) : x = y :=
  Real.strictMonoOn_tan.injOn hx hy h

def october : Chart ℝ where
  tilt := Real.tan
  phase := circle
  clock := clock
  launch := Real.tan
  wedgeOK := narrow
  phaseOK := narrow
  speedOK := speedOK
  beamOK := beamOK
  wedgeInj := fun hx hy => beamInjective (narrowInside hx) (narrowInside hy)
  phaseInj := fun hx hy => narrowInjective hx hy
  clockInj := fun hx hy => clockInjective hx hy
  beamInj := fun hx hy => beamInjective hx hy
  unit := fun {_} _ => unitCircle _
  prior := Or.inr (fun h => Real.cos_pos_of_mem_Ioo (narrowInside h))

def december : Chart ℝ where
  tilt := Real.tan
  phase := circle
  clock := clock
  launch := Real.tan
  wedgeOK := nonnegative
  phaseOK := full
  speedOK := speedOK
  beamOK := beamOK
  wedgeInj := fun hx hy => beamInjective (nonnegativeInside hx) (nonnegativeInside hy)
  phaseInj := fun hx hy => fullInjective hx hy
  clockInj := fun hx hy => clockInjective hx hy
  beamInj := fun hx hy => beamInjective hx hy
  unit := fun {_} _ => unitCircle _
  prior := Or.inl (fun h => Real.tan_nonneg_of_nonneg_of_le_pi_div_two h.1
    (nonnegativeInside h).2.le)


/-- Physical orientation at t = 1/20 s as a rotated first face. -/
theorem clockAdvance (w p N : ℝ) :
    turn (clock N) (times (tan w) (circle p)) =
      times (tan w) (circle (p + stepAngle N)) := by
  apply Prod.ext
  · change cos (stepAngle N) * (tan w * cos p) - sin (stepAngle N) * (tan w * sin p) =
        tan w * cos (p + stepAngle N)
    rw [Real.cos_add]
    ring
  · change sin (stepAngle N) * (tan w * cos p) + cos (stepAngle N) * (tan w * sin p) =
        tan w * sin (p + stepAngle N)
    rw [Real.sin_add]
    ring

theorem positiveReadout {r : Beam ℝ} {n : ℝ} (v : ValidBeam r n) :
    r.H = Real.sqrt (n*n / (1+inner r.r r.r)) ∧
    r.z = Real.sqrt (1-inner r.q r.q) ∧
    r.s = over (times n r.r) (Real.sqrt (1-(n*n-1)*inner r.r r.r)) := by
  obtain ⟨D, pos, eq, e⟩ := externalSlope v
  have air : 1-inner r.q r.q = r.z * r.z := by
    have := v.air
    linarith
  refine ⟨?_,?_,?_⟩
  · rw [← glassAxial v, ← pow_two, Real.sqrt_sq v.transmitted.le]
  · rw [air, ← pow_two, Real.sqrt_sq v.forward.le]
  · rw [← eq, ← pow_two, Real.sqrt_sq pos.le]
    exact e

theorem octoberReadout {a b : Native ℝ} {r t : Beam ℝ}
    (ha : Physical october a r) (hb : Physical october b t)
    (e : SameOptics october a b r t) : a = b ∧ r = t :=
  physicalReadout ha hb e

theorem decemberReadout {a b : Native ℝ} {r t : Beam ℝ}
    (ha : Physical december a r) (hb : Physical december b t)
    (e : SameOptics december a b r t) : a = b ∧ r = t :=
  physicalReadout ha hb e

#print axioms clockAdvance
#print axioms positiveReadout
#print axioms clockInjective
#print axioms octoberReadout
#print axioms decemberReadout

end
end Wedge.Readout.RealClock
