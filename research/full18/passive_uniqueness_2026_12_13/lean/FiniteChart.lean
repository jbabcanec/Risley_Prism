import AnalyticStage
import PhysicalReadout
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

/-! The finite one-screen record as an analytic map on an explicit
18-dimensional chart. The phase and wedge angles are in radians.
Frequencies are in turns per second and the timestamps are exact reals.
Admissibility is tested only at the requested exposures. -/
open Filter Topology Real
noncomputable section
namespace Wedge.AnalyticOptics.Record
open Wedge.Terminal
abbrev Native := Wedge.Readout.Native ℝ
abbrev Rotor := Wedge.Readout.Rotor ℝ
abbrev Parameters := Fin 18 → ℝ

/-- In order: three speeds, three wedge angles, three phases, three
indices, detector distance, common gap, two launch angles and two
source offsets. The additions in the rotor indices are modulo 18,
but none wraps since 0 ≤ i < 3. -/
def unpack (x : Parameters) : Native where
  rotor i := { speed := x (Fin.castLE (by decide : 3 ≤ 18) i), wedge := x ((Fin.castLE (by decide : 3 ≤ 18) i)+3),
               phase := x ((Fin.castLE (by decide : 3 ≤ 18) i)+6), glass := x ((Fin.castLE (by decide : 3 ≤ 18) i)+9) }
  distance := x 12
  gap := x 13
  beam := (x 14,x 15)
  offset := (x 16,x 17)

def angle (a : Rotor) (t : ℝ) := 2 * π * a.speed * t + a.phase

def face (a : Rotor) (t : ℝ) : Plane :=
  (tan a.wedge * cos (angle a t), tan a.wedge * sin (angle a t))

def slope (v : Native) : Plane := (tan v.beam.1, tan v.beam.2)
def lengthSq (v : Native) := 1 + dot (slope v) (slope v)
def momentum (v : Native) := inside (slope v) (Real.sqrt (lengthSq v))
def entry (v : Native) := advance v.offset 6 (slope v)

def snapshot (v : Native) (t : ℝ) : Scanner where
  p := entry v
  q := momentum v
  u₁ := face (v.rotor 0) t
  u₂ := face (v.rotor 1) t
  u₃ := face (v.rotor 2) t
  n₁ := (v.rotor 0).glass
  n₂ := (v.rotor 1).glass
  n₃ := (v.rotor 2).glass
  g := v.gap
  d := v.distance

def Principal (z : ℝ) := z ∈ Set.Ioo (-(π/2)) (π/2)
structure Chart (v : Native) : Prop where
  wedge : ∀ i, Principal (v.rotor i).wedge
  ax : Principal v.beam.1
  ay : Principal v.beam.2

theorem lengthPos (v : Native) : 0 < lengthSq v := by
  unfold lengthSq dot
  nlinarith [sq_nonneg (slope v).1, sq_nonneg (slope v).2]

variable {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {x : X}

structure Inputs (v : X → Native) (x : X) : Prop where
  speed : ∀ i, AnalyticAt ℝ (fun y => ((v y).rotor i).speed) x
  tilt : ∀ i, AnalyticAt ℝ (fun y => ((v y).rotor i).wedge) x
  phase : ∀ i, AnalyticAt ℝ (fun y => ((v y).rotor i).phase) x
  index : ∀ i, AnalyticAt ℝ (fun y => ((v y).rotor i).glass) x
  distance : AnalyticAt ℝ (fun y => (v y).distance) x
  spacing : AnalyticAt ℝ (fun y => (v y).gap) x
  ax : AnalyticAt ℝ (fun y => (v y).beam.1) x
  ay : AnalyticAt ℝ (fun y => (v y).beam.2) x
  offset : AnalyticAt ℝ (fun y => (v y).offset) x

theorem unpackAnalytic (x : Parameters) : Inputs unpack x := by
  have coords : ∀ i : Fin 18, AnalyticAt ℝ (fun y : Parameters => y i) x := by
    apply (analyticAt_pi_iff (f := fun (i : Fin 18) (y : Parameters) => y i)).mp
    exact analyticAt_id
  exact ⟨fun i => coords _,fun i => coords _,fun i => coords _,fun i => coords _,
    coords 12,coords 13,coords 14,coords 15,(coords 16).prod (coords 17)⟩

private theorem tangent {f : X → ℝ} (h : AnalyticAt ℝ f x) (p : Principal (f x)) :
    AnalyticAt ℝ (fun y => tan (f y)) x := by
  have hs := Real.analyticAt_sin.comp h
  have hc := Real.analyticAt_cos.comp h
  have e : (fun y => tan (f y)) = ((Real.sin ∘ f)/(Real.cos ∘ f)) := by
    funext y
    exact Real.tan_eq_sin_div_cos _
  rw [e]
  exact hs.div hc (Real.cos_pos_of_mem_Ioo p).ne'

private theorem principalNear {f : X → ℝ} (h : AnalyticAt ℝ f x) (p : Principal (f x)) :
    ∀ᶠ y in 𝓝 x, Principal (f y) := by
  exact h.continuousAt.preimage_mem_nhds (isOpen_Ioo.mem_nhds p)

variable {v : X → Native}

theorem chartNear (h : Inputs v x) (p : Chart (v x)) : ∀ᶠ y in 𝓝 x, Chart (v y) := by
  have wedges : ∀ᶠ y in 𝓝 x, ∀ i, Principal ((v y).rotor i).wedge :=
    Filter.eventually_all.mpr (fun i => principalNear (h.tilt i) (p.wedge i))
  filter_upwards [wedges,principalNear h.ax p.ax,principalNear h.ay p.ay]
    with y w ax ay
  exact ⟨w,ax,ay⟩

theorem snapshotAnalytic (h : Inputs v x) (p : Chart (v x)) (t : ℝ) :
    Scanner.Inputs (fun y => snapshot (v y) t) x := by
  have k (c : ℝ) : AnalyticAt ℝ (fun _ : X => c) x := analyticAt_const
  have hs : AnalyticAt ℝ (fun y => slope (v y)) x :=
    (tangent h.ax p.ax).prod (tangent h.ay p.ay)
  have hl : AnalyticAt ℝ (fun y => lengthSq (v y)) x := (k 1).add (dotAnalytic hs hs)
  have hm : AnalyticAt ℝ (fun y => momentum (v y)) x :=
    insideAnalytic hs (sqrtAnalytic hl (lengthPos (v x))) (Real.sqrt_pos.2 (lengthPos (v x))).ne'
  have hu (i : Fin 3) : AnalyticAt ℝ (fun y => face ((v y).rotor i) t) x := by
    have a : AnalyticAt ℝ (fun y => angle ((v y).rotor i) t) x :=
      (((k (2*π)).mul (h.speed i)).mul (k t)).add (h.phase i)
    have w := tangent (h.tilt i) (p.wedge i)
    exact (w.mul (Real.analyticAt_cos.comp a)).prod (w.mul (Real.analyticAt_sin.comp a))
  exact ⟨advanceAnalytic h.offset (k 6) hs,hm, hu 0,hu 1,hu 2,
    h.index 0,h.index 1,h.index 2,h.spacing,h.distance⟩

variable {ι : Type*} [Fintype ι]

def observations (time : ι → ℝ) (v : Native) (i : ι) : Plane := (snapshot v (time i)).screen

structure Admissible (time : ι → ℝ) (v : Native) : Prop where
  chart : Chart v
  strict : ∀ i, (snapshot v (time i)).Strict

/-- A common neighborhood works for all finitely many timestamps,
even if the list contains repeated or irregular times. -/
theorem finiteAnalytic {time : ι → ℝ} (h : Inputs v x) (p : Admissible time (v x)) :
    AnalyticAt ℝ (fun y => observations time (v y)) x ∧
    ∀ᶠ y in 𝓝 x, Admissible time (v y) := by
  have q (i : ι) := snapshotAnalytic h p.chart (time i)
  constructor
  · exact AnalyticAt.pi (f := fun i y => (snapshot (v y) (time i)).screen)
      (fun i => Scanner.screenAnalytic (q i) (p.strict i))
  · have r : ∀ᶠ y in 𝓝 x, ∀ i, (snapshot (v y) (time i)).Strict :=
      Filter.eventually_all.mpr (fun i => (Scanner.tripleAnalytic (q i) (p.strict i)).2)
    filter_upwards [chartNear h p.chart, r] with y a b
    exact ⟨a,b⟩

def domain (time : ι → ℝ) := {x : Parameters | Admissible time (unpack x)}
def trace (time : ι → ℝ) (x : Parameters) := observations time (unpack x)

theorem finiteChart (time : ι → ℝ) :
    IsOpen (domain time) ∧ AnalyticOnNhd ℝ (trace time) (domain time) := by
  constructor
  · exact isOpen_iff_mem_nhds.mpr fun x p =>
      (finiteAnalytic (time := time) (unpackAnalytic x) p).2
  · exact fun x p => (finiteAnalytic (time := time) (unpackAnalytic x) p).1

def clock20 (m : ℕ) (i : Fin m) : ℝ := i.val / (20:ℝ)

theorem chart20 (m : ℕ) :
    IsOpen (domain (clock20 m)) ∧
    AnalyticOnNhd ℝ (trace (clock20 m)) (domain (clock20 m)) :=
  finiteChart _

theorem chart17 : IsOpen (domain (clock20 17)) ∧
    AnalyticOnNhd ℝ (trace (clock20 17)) (domain (clock20 17)) := chart20 17

#print axioms snapshotAnalytic
#print axioms finiteAnalytic
#print axioms chart17
end Wedge.AnalyticOptics.Record
end

