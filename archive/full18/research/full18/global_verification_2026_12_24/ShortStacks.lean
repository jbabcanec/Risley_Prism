import ActiveGlass

/-! Compare the three-stage experiment with genuinely shorter stacks.
A virtual plane plate of index one can be put before the original
entrance point. The beam offset is free. The ray reaching every
original interface and the final screen stays unchanged. -/
noncomputable section
namespace Wedge.ShortStacks
open Wedge.AnalyticOptics Wedge.Candidates Wedge.Terminal Wedge.Sampling
open Wedge.Readout.RealClock
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

def slope (b : Plane) : Plane := (Real.tan b.1, Real.tan b.2)
def incident (b : Plane) := inside (slope b) (Real.sqrt (1 + dot (slope b) (slope b)))
def back (p q : Plane) (g : ℝ) :=
  advance p (-(3+g)) (inside q (Real.sqrt (1 - dot q q)))

theorem undo_advance (p v : Plane) (d : ℝ) :
    advance (advance p (-d) v) d v = p := by
  ext <;> simp [advance]

theorem neutral (p q : Plane) {g : ℝ} (hg : 0 < g) (hq : 0 < 1 - dot q q) :
    let a : StageInput := ⟨back p q g, q, (0,0), 1, g⟩
    a.Strict ∧ a.y = p ∧ a.Q = q := by
  let a : StageInput := ⟨back p q g, q, (0,0), 1, g⟩
  have glass : a.glass = 1 - dot q q := by simp [StageInput.glass,a]
  have hp : 0 < a.H := Real.sqrt_pos.mpr (glass.symm ▸ hq)
  have entry : a.P = a.H := by simp [StageInput.P,a,dot]
  have discr : a.discr = a.H*a.H := by rw [StageInput.discr,entry]; simp [a]
  have e : a.E = a.H := by rw [StageInput.E,discr,← pow_two,Real.sqrt_sq hp.le]
  have z : a.Z = a.H := by rw [StageInput.Z,entry,e]; simp
  have t : a.t = 0 := by simp [StageInput.t,a,dot]
  have h : a.Strict := by
    exact ⟨zero_lt_one,hg,hq,glass.symm ▸ hq,entry.symm ▸ hp,
      discr.symm ▸ mul_pos hp hp,z.symm ▸ hp,
      by rw [StageInput.innerLength,t]; norm_num,
      by rw [StageInput.outerLength,t,sub_zero]; exact hg⟩
  have result := transparent_stage a h rfl
  have hr : a.r = inside q (Real.sqrt (1 - dot q q)) := by
    rw [StageInput.r,StageInput.H,glass]
  rw [hr] at result
  change a.out = (advance (back p q g) (3+g) (inside q (Real.sqrt (1 - dot q q))),q) at result
  rw [back,undo_advance] at result
  exact ⟨h,congrArg Prod.fst result,congrArg Prod.snd result⟩

structure RotorOK (s : ℝ) (r : Record.Rotor) : Prop where
  rate : |r.speed| < s/2
  tilt : Record.Principal r.wedge
  start : full r.phase
  index : 1 ≤ r.glass

structure Pair where
  p : Plane
  beam : Plane
  a : Record.Rotor
  b : Record.Rotor
  g : ℝ
  d : ℝ

namespace Pair
variable (w : Pair)

def first (t : ℝ) : StageInput :=
  ⟨w.p,incident w.beam,Record.face w.a t,w.a.glass,w.g⟩
def last (t : ℝ) : StageInput :=
  ⟨(w.first t).y,(w.first t).Q,Record.face w.b t,w.b.glass,w.d⟩

structure Valid (s : ℝ) : Prop where
  ax : Record.Principal w.beam.1
  ay : Record.Principal w.beam.2
  a : RotorOK s w.a
  b : RotorOK s w.b
  strict : ∀ i, (w.first (clock s 17 i)).Strict ∧ (w.last (clock s 17 i)).Strict

def offset := advance (back w.p (incident w.beam) w.g) (-6) (slope w.beam)
def padded : Record.Parameters :=
  ![0,w.a.speed,w.b.speed,0,w.a.wedge,w.b.wedge,0,w.a.phase,w.b.phase,
    1,w.a.glass,w.b.glass,w.d,w.g,w.beam.1,w.beam.2,w.offset.1,w.offset.2]

def scan (t : ℝ) := Record.snapshot (Record.unpack w.padded) t

theorem pad_first (t : ℝ) :
    (w.scan t).one = ⟨back w.p (incident w.beam) w.g,incident w.beam,(0,0),1,w.g⟩ := by
  have f : Record.face ((Record.unpack w.padded).rotor 0) t = (0,0) := by
    have z : ((Record.unpack w.padded).rotor 0).wedge = 0 := rfl
    simp [Record.face,z]
  have p : Record.entry (Record.unpack w.padded) = back w.p (incident w.beam) w.g :=
    undo_advance _ (slope w.beam) 6
  change (⟨Record.entry (Record.unpack w.padded),incident w.beam,
    Record.face ((Record.unpack w.padded).rotor 0) t,1,w.g⟩ : StageInput) = _
  rw [f,p]

theorem realize (t : ℝ) (ha : (w.first t).Strict) (hb : (w.last t).Strict) :
    (w.scan t).Strict ∧ (w.scan t).screen = (w.last t).y := by
  have h : (w.scan t).one.Strict ∧ (w.scan t).one.y = w.p ∧
      (w.scan t).one.Q = incident w.beam := by
    rw [pad_first]
    exact neutral _ _ ha.spacing ha.incident
  have mid : (w.scan t).two = w.first t := by
    rw [Scanner.two,h.2.1,h.2.2]
    rfl
  have fin : (w.scan t).three = w.last t := by
    rw [Scanner.three,mid]
    rfl
  exact ⟨⟨h.1,mid.symm ▸ ha,fin.symm ▸ hb⟩,congrArg StageInput.y fin⟩

theorem embed {s : ℝ} (hs : 0 < s) (v : w.Valid s) {x : Record.Parameters}
    (eq : ∀ i, Record.trace (clock s 9) x i = (w.last (clock s 9 i)).y) :
    w.padded ∈ fiber s 9 x := by
  have z : Record.Principal 0 := ⟨by linarith [Real.pi_pos],by positivity⟩
  refine ⟨⟨⟨?_,v.ax,v.ay⟩,?_⟩,?_,?_,?_⟩
  · intro i
    fin_cases i
    · exact z
    · exact v.a.tilt
    · exact v.b.tilt
  · intro i
    exact (w.realize _ (v.strict i).1 (v.strict i).2).1
  · intro i
    fin_cases i
    · exact le_rfl
    · exact v.a.index
    · exact v.b.index
  · intro j
    have zr : |(0:ℝ)| < s/2 := by rw [abs_zero]; positivity
    have zp : full 0 := ⟨le_rfl,by positivity⟩
    fin_cases j
    · exact zr
    · exact v.a.rate
    · exact v.b.rate
    · exact z
    · exact v.a.tilt
    · exact v.b.tilt
    · exact zp
    · exact v.a.start
    · exact v.b.start
    · exact v.ax
    · exact v.ay
  · funext i
    obtain ⟨ha,hb⟩ := v.strict (Fin.castLE (by decide : 9 ≤ 17) i)
    exact (eq i).trans (w.realize _ ha hb).2.symm

end Pair

#print axioms undo_advance
#print axioms neutral
#print axioms Pair.pad_first
#print axioms Pair.realize
#print axioms Pair.embed
end Wedge.ShortStacks

