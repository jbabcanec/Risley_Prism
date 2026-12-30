import Audit
import TimeBox
import Registration

namespace PhaseScan
open Real
noncomputable section

def toSpot (p : LPoint) : Spot := ((p.1:ℝ)/iScale,(p.2:ℝ)/iScale)

private theorem from_cell {x y : ℝ} {t u : IBox × IBox}
    (hc : TrigOK x t) (hu : TrigOK y u) {p : LPoint} {R : ℤ}
    (h : withinCell (rotateCell t u) p R = true) :
    Within (toSpot p) (Pair.rotate x (Pair.spot (sin y) (cos y)))
      (√((R:ℝ)/(iScale:ℝ)^2)*9/200) := by
  obtain ⟨v,s⟩ := Bool.and_eq_true_iff.mp h
  have w := local_box hu.1 hu.2 v
  exact score_ok ((hc.2.mul w.1).sub (hc.1.mul w.2))
    ((hc.1.mul w.1).add (hc.2.mul w.2)) s

namespace RunData
variable (d : RunData)

def target (i : Fin d.size) := toSpot (d.raw i)
def atAnchor := anchored d.target (toSpot d.anchor)
def sequence := replaySeq d.count d.offset
def rig := Pair.train (ct d.ticks) (cu d.ticks d.sequence)
def radius := √((d.radiusSq:ℝ)/(iScale:ℝ)^2)
def bound := d.radius*9/200

private theorem target_eq (i : Fin d.size) : d.atAnchor i = toSpot (d.shifted i) := by
  simp only [atAnchor,target,anchored,toSpot,shifted,Int.cast_sub,sub_div]

private theorem step (h : d.Passed) : ∀ i, |d.sequence (i+1)-d.sequence i| ≤ 1 :=
  replay_step (Nat.mul_pos h.ticks h.turns) (fun i hi => (h.knots i hi).2.1)

theorem mechanics (h : d.Passed) : MotorOK d.ticks d.turns d.sequence :=
  motor_ok h.ticks h.turns (step d h) (replay_period d.count d.offset)

private theorem visit (h : d.Passed) {x : ℝ} {j : ℤ} (hx : |x-j| ≤ 1/2)
    {p : Fin d.size}
    (a : withinCell (d.cell (cyclic d.count j)) (d.shifted p) d.radiusSq = true) :
    Within (d.atAnchor p) (d.rig.trace x) d.bound := by
  have hj : cyclic d.count j < d.count := cyclic_lt (Nat.mul_pos h.ticks h.turns) _
  have hu := control_cone (n:=d.ticks) (m:=d.turns) (z:=d.offset)
    h.ticks (d.step h) (h.knots _ hj).1 hx
  rw [target_eq,rig,pair_trace]
  exact from_cell (time_cone h.ticks h.turns hx) hu a

/-- Every original point has a real visit and every real time is covered.
The integer index may lie in any period, on either side of the seam. -/
theorem coverage (h : d.Passed) : ScanCovers d.atAnchor d.rig.trace d.bound := by
  constructor
  · intro p
    obtain ⟨_,hj,hw⟩ := h.pixels p p.isLt
    let j := d.forward p
    refine ⟨(j:ℝ),d.visit h (j:=(j:ℤ)) ?_ ?_⟩
    · norm_num
    · rw [cyclic_nat hj]
      exact hw
  · intro x
    let j := ⌊x+1/2⌋
    have hx : |x-j| ≤ 1/2 := by
      dsimp [j]
      rw [abs_le]
      exact ⟨by linarith only [Int.floor_le (x+1/2)],
             by linarith only [Int.lt_floor_add_one (x+1/2)]⟩
    let i := cyclic d.count j
    have hi : i < d.count := cyclic_lt (Nat.mul_pos h.ticks h.turns) _
    obtain ⟨_,_,hb,hw⟩ := h.knots i hi
    let p : Fin d.size := ⟨d.backward i,hb⟩
    have hv := d.visit h hx (p:=p) hw
    refine ⟨p,?_⟩
    unfold Within at hv ⊢
    linarith only [hv]

theorem radius_exact (h : d.Passed) :
    (∀ i, (d.target i).1^2+(d.target i).2^2 ≤ d.radius^2) ∧
    ∃ i, (d.target i).1^2+(d.target i).2^2 = d.radius^2 := by
  have hr : 0 ≤ (d.radiusSq:ℝ) := by exact_mod_cast h.radius
  have he : d.radius^2 = (d.radiusSq:ℝ)/(iScale:ℝ)^2 := Real.sq_sqrt
    (div_nonneg hr (sq_nonneg _))
  have eq (p : Fin d.size) :
      (d.target p).1^2+(d.target p).2^2 = (d.sqRadius p:ℝ)/(iScale:ℝ)^2 := by
    simp only [target,toSpot,div_pow,← add_div,sqRadius,Int.cast_add,Int.cast_pow]
  constructor
  · intro p
    rw [eq,he]
    apply div_le_div_of_nonneg_right _ (sq_nonneg _)
    exact_mod_cast (h.pixels p p.isLt).1
  · refine ⟨⟨d.outer,h.outer⟩,?_⟩
    rw [eq,he]
    exact congrArg (fun a : ℤ => (a:ℝ)/(iScale:ℝ)^2) h.attained

end RunData
end
end PhaseScan

#print axioms PhaseScan.RunData.mechanics
#print axioms PhaseScan.RunData.coverage
#print axioms PhaseScan.RunData.radius_exact
