import FiniteChart
import Ranks
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

noncomputable section
open Real Filter Topology
namespace Wedge.WitnessClock
open Wedge.Minor
open Wedge.AnalyticOptics

/-! The rotation witness and the clock derivative for the real 20 Hz
chart. These equations hold for every tick, including zero. -/

def halfDen (j : ℕ) : ℤ := if j = 0 then 20 else if j = 1 then 10 else 4

def omega (j : ℕ) : ℝ := 2 * arctan (1/(halfDen j : ℝ))

def speed (j : ℕ) : ℝ := 20 * omega j / (2*π)

theorem halfDen_ge (j : ℕ) : (4:ℝ) ≤ (halfDen j : ℝ) := by
  unfold halfDen
  split_ifs <;> norm_num

theorem speedBounds (j : ℕ) : 0 < speed j ∧ speed j < 2 := by
  have h := halfDen_ge j
  have pos : 0 < (halfDen j : ℝ) := by linarith
  have u : 0 < arctan (1/(halfDen j : ℝ)) := Real.arctan_pos.mpr (by positivity)
  have v := Real.lt_tan u (Real.arctan_lt_pi_div_two _)
  rw [Real.tan_arctan] at v
  have hi : 1/(halfDen j : ℝ) ≤ 1/4 := one_div_le_one_div_of_le (by norm_num) h
  unfold speed omega
  refine ⟨by positivity, (div_lt_iff₀ (by positivity : (0:ℝ) < 2*π)).mpr ?_⟩
  linarith only [v,hi,Real.pi_gt_three]

theorem speedPrior (j : ℕ) : -(7/2) < speed j ∧ speed j < 7/2 := by
  obtain ⟨l,u⟩ := speedBounds j
  constructor <;> linarith

theorem stepAngle (k j : ℕ) :
    2 * π * speed j * ((k:ℝ)/20) = (k:ℝ) * omega j := by
  unfold speed
  have p : π ≠ 0 := Real.pi_pos.ne'
  field_simp

private theorem halfAngle {t : ℝ} (ht : t ≠ 0) :
    cos (2 * arctan (1/t)) * (t*t+1) = t*t-1 ∧
    sin (2 * arctan (1/t)) * (t*t+1) = 2*t := by
  let x := arctan (1/t)
  have trig : tan x = 1/t := Real.tan_arctan _
  rw [Real.tan_eq_sin_div_cos] at trig
  have cp : cos x ≠ 0 := (Real.cos_arctan_pos _).ne'
  have st : cos x = sin x * t := by
    rw [div_eq_div_iff cp ht, one_mul] at trig
    exact trig.symm
  have h : (sin x)^2 * (t*t+1) = 1 := by
    have norm := Real.cos_sq_add_sin_sq x
    rw [st] at norm
    linarith only [norm]
  change cos (2*x)*(t*t+1) = t*t-1 ∧ sin (2*x)*(t*t+1) = 2*t
  rw [Real.cos_two_mul',Real.sin_two_mul,st]
  constructor
  · calc
      _ = (t*t-1) * ((sin x)^2 * (t*t+1)) := by ring
      _ = _ := by rw [h,mul_one]
  · calc
      _ = 2*t * ((sin x)^2 * (t*t+1)) := by ring
      _ = _ := by rw [h,mul_one]

/-- Numerator identities before the common denominator is divided out. -/
theorem recurrence (k : ℕ) (t : ℤ) (ht : (t:ℝ) ≠ 0) :
    let w := 2*arctan (1/(t:ℝ))
    (0:ℝ) < ((rot t k).den : ℝ) ∧
    ((rot t k).c : ℝ) = cos ((k:ℝ)*w) * ((rot t k).den : ℝ) ∧
    ((rot t k).s : ℝ) = sin ((k:ℝ)*w) * ((rot t k).den : ℝ) := by
  let w := 2*arctan (1/(t:ℝ))
  have hw : cos w * ((t:ℝ)*t+1) = (t:ℝ)*t-1 ∧
      sin w * ((t:ℝ)*t+1) = 2*(t:ℝ) := halfAngle ht
  induction k with
  | zero => simp [rot]
  | succ k ih =>
    obtain ⟨hn,hc,hs⟩ := ih
    simp only [rot, Int.cast_sub, Int.cast_add, Int.cast_mul, Int.cast_ofNat,
      Int.cast_one, Nat.cast_succ, add_mul, one_mul, cos_add, sin_add]
    have nn : 0 < (t:ℝ)*t + 1 := by nlinarith [sq_nonneg (t:ℝ)]
    refine ⟨by simpa only [add_mul,one_mul] using mul_pos nn hn,?_,?_⟩
    · rw [hc, hs, ← hw.1, ← hw.2]
      ring
    · rw [hc, hs, ← hw.1, ← hw.2]
      ring

theorem witnessRotation (k j : ℕ) :
    ((cosK k j).value : ℝ) = cos (2*π*speed j*((k:ℝ)/20)) ∧
    ((sinK k j).value : ℝ) = sin (2*π*speed j*((k:ℝ)/20)) := by
  rw [stepAngle]
  have n : (halfDen j : ℝ) ≠ 0 := by linarith [halfDen_ge j]
  obtain ⟨hd,hc,hs⟩ := recurrence k (halfDen j) n
  change ((rot (halfDen j) k).c : ℝ) / ((rot (halfDen j) k).den : ℝ) =
       cos ((k:ℝ)*omega j) ∧
       ((rot (halfDen j) k).s : ℝ) / ((rot (halfDen j) k).den : ℝ) =
       sin ((k:ℝ)*omega j)
  exact ⟨(div_eq_iff hd.ne').mpr hc,(div_eq_iff hd.ne').mpr hs⟩

/-- The real native chart with zero initial phase and prescribed tilt
slope has exactly the rationally rotated face. -/
theorem witnessFace (j k : ℕ) (s n : ℝ) :
    Record.face ⟨speed j,arctan s,0,n⟩ ((k:ℝ)/20) =
      (s * (cosK k j).value, s * (sinK k j).value) := by
  obtain ⟨u,v⟩ := witnessRotation k j
  simp only [Record.face, Record.angle,Real.tan_arctan,add_zero,u,v]

#print axioms speedBounds
#print axioms witnessRotation
#print axioms witnessFace

/-- Change only the chosen speed and phase, before forming the exact
coupled three-stage screen point. -/
def shifted (v : Record.Native) (i : Fin 3) (dN dφ : ℝ) : Record.Native :=
  { v with rotor := fun j =>
    { v.rotor j with
      speed := (v.rotor j).speed + if j = i then dN else 0
      phase := (v.rotor j).phase + if j = i then dφ else 0 } }

def tick (k : ℕ) : ℝ := (k:ℝ)/20
def factor (k : ℕ) : ℝ := 2*π*(k:ℝ)/20

theorem tickIdentity (v : Record.Native) (i : Fin 3) (k : ℕ) (s : ℝ) :
    Record.snapshot (shifted v i s 0) (tick k) =
    Record.snapshot (shifted v i 0 (factor k*s)) (tick k) := by
  have eq (j : Fin 3) :
      Record.face ((shifted v i s 0).rotor j) (tick k) =
      Record.face ((shifted v i 0 (factor k*s)).rotor j) (tick k) := by
    have ang : Record.angle ((shifted v i s 0).rotor j) (tick k) =
        Record.angle ((shifted v i 0 (factor k*s)).rotor j) (tick k) := by
      simp only [Record.angle, shifted, tick, factor]
      split_ifs <;> ring
    rw [Record.face,Record.face,ang]
    rfl
  rw [Record.snapshot,Record.snapshot,eq 0,eq 1,eq 2]
  rfl

def speedSpot (v : Record.Native) (i : Fin 3) (k : ℕ) (s : ℝ) :=
  (Record.snapshot (shifted v i s 0) (tick k)).screen

def phaseSpot (v : Record.Native) (i : Fin 3) (k : ℕ) (s : ℝ) :=
  (Record.snapshot (shifted v i 0 s) (tick k)).screen

theorem clockDerivative (v : Record.Native) (i : Fin 3) (k : ℕ) :
    deriv (speedSpot v i k) 0 = factor k • deriv (phaseSpot v i k) 0 := by
  have eq : speedSpot v i k = fun s => phaseSpot v i k (factor k*s) := by
    funext s
    unfold speedSpot phaseSpot
    rw [tickIdentity]
  rw [eq,deriv_comp_mul_left,mul_zero]

/-- Radians of advance per exposure instead of turns per second.
In these coordinates the exact multiplier in rank_bridge.md is k. -/
def advanceSpot (v : Record.Native) (i : Fin 3) (k : ℕ) (s : ℝ) :=
  speedSpot v i k (20*s/(2*π))

theorem advanceDerivative (v : Record.Native) (i : Fin 3) (k : ℕ) :
    deriv (advanceSpot v i k) 0 = (k:ℝ) • deriv (phaseSpot v i k) 0 := by
  have eq : advanceSpot v i k = fun s => phaseSpot v i k ((k:ℝ)*s) := by
    funext s
    have eqs : factor k * (20*s/(2*π)) = (k:ℝ)*s := by
      unfold factor
      have pn := Real.pi_pos.ne'
      field_simp
    unfold advanceSpot speedSpot phaseSpot
    rw [tickIdentity,eqs]
  rw [eq,deriv_comp_mul_left,mul_zero]

#print axioms tickIdentity
#print axioms clockDerivative
#print axioms advanceDerivative

private theorem phaseInputs (v : Record.Native) (i : Fin 3) :
    Record.Inputs (fun s => shifted v i 0 s) 0 := by
  refine ⟨?_,?_,?_,?_,analyticAt_const (v := v.distance),analyticAt_const (v := v.gap),
    analyticAt_const (v := v.beam.1),analyticAt_const (v := v.beam.2),
    analyticAt_const (v := v.offset)⟩
  · intro j
    exact analyticAt_const (v := (v.rotor j).speed + if j = i then 0 else 0)
  · intro j
    exact analyticAt_const (v := (v.rotor j).wedge)
  · intro j
    have h : AnalyticAt ℝ (fun s : ℝ => if j = i then s else 0) 0 := by
      by_cases e : j = i
      · simp only [if_pos e]; exact analyticAt_id
      · simp only [if_neg e]; exact analyticAt_const
    exact (analyticAt_const (v := (v.rotor j).phase)).add h
  · intro j
    exact analyticAt_const (v := (v.rotor j).glass)

theorem phaseAnalytic (v : Record.Native) (i : Fin 3) (k : ℕ)
    (p : Record.Chart v) (a : (Record.snapshot v (tick k)).Strict) :
    AnalyticAt ℝ (phaseSpot v i k) 0 := by
  have e : shifted v i 0 0 = v := by
    simp [shifted]
  have p₀ : Record.Chart (shifted v i 0 0) := e.symm ▸ p
  have strict : (Record.snapshot (shifted v i 0 0) (tick k)).Strict := by rw [e]; exact a
  exact Scanner.screenAnalytic (Record.snapshotAnalytic (phaseInputs v i) p₀ (tick k)) strict

/-- Genuine derivatives under the physical guard hypotheses, including
row zero. No convention for derivatives of nonsmooth maps is used. -/
theorem speedDerivativeAt (v : Record.Native) (i : Fin 3) (k : ℕ)
    (p : Record.Chart v) (a : (Record.snapshot v (tick k)).Strict) :
    HasDerivAt (speedSpot v i k) (factor k • deriv (phaseSpot v i k) 0) 0 := by
  have eq : speedSpot v i k = fun s => phaseSpot v i k (factor k*s) := by
    funext s
    unfold speedSpot phaseSpot
    rw [tickIdentity]
  have ha := (phaseAnalytic v i k p a).differentiableAt.hasDerivAt
  have hb : HasDerivAt (fun s => factor k*s) (factor k) 0 := by
    simpa only [mul_one] using (hasDerivAt_id' (0:ℝ)).const_mul (factor k)
  rw [eq]
  exact ha.scomp_of_eq 0 hb (mul_zero _).symm

#print axioms phaseAnalytic
#print axioms speedDerivativeAt
end Wedge.WitnessClock
end

