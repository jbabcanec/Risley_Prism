import RealStages
import ScaledColumn

/-! Normalized derivative limit for the actual positive-root Snell
scanner along a regular analytic column. The input contains no
supplied intermediate directions, positions, or formal jets. -/
open Filter Topology
noncomputable section
namespace Wedge.GermJet.Column
open Wedge.Jet Wedge.AnalyticOptics
set_option maxHeartbeats 950000

variable (c : Column)

/-- The real three-prism instrument evaluated at (scale, variation). -/
def scanner (v : T) : Scanner :=
  family (entrancePoint c.origin c.x) c.x c.tilt₁ c.tilt₂ c.tilt₃
    c.n₁ c.n₂ c.n₃ c.gap c.dist v

/-- False selects the horizontal coordinate, true the vertical one. -/
def trace (axis : Bool) (t s : ℝ) : ℝ :=
  if axis then (c.scanner (t,s)).screen.2 else (c.scanner (t,s)).screen.1

theorem traceAnalytic (h : c.Regular) :
    AnalyticAt ℝ (fun v => (c.scanner v).screen) 0 ∧
    ∀ᶠ v in 𝓝 (0:T), (c.scanner v).Strict := by
  have i : Scanner.Inputs c.scanner 0 :=
    familyInputs (entrancePoint c.origin c.x) c.x c.tilt₁ c.tilt₂ c.tilt₃
      c.n₁ c.n₂ c.n₃ c.gap c.dist
  have p : (c.scanner 0).Strict :=
    familyStrict (entrancePoint c.origin c.x) c.x c.tilt₁ c.tilt₂ c.tilt₃
      c.n₁ c.n₂ c.n₃ c.gap c.dist
      (lt_trans zero_lt_one h.n₁) (lt_trans zero_lt_one h.n₂)
      (lt_trans zero_lt_one h.n₃) h.gap h.dist
  exact ⟨Scanner.screenAnalytic i p, (Scanner.tripleAnalytic i p).2⟩

theorem actualRays (h : c.Regular) :
    ∃ a b d : Stage A,
       c.Rays a b d (entrancePoint c.origin c.x) (sourceZ c.x) ∧
       ∀ v, vec (ev v) (d.next (b.next (a.next (entrancePoint c.origin c.x)))) =
         (c.scanner v).screen := by
  obtain ⟨a,b,d,ua,ub,ud,na,nb,nd,ga,_,dd,valid,point⟩ :=
    realStages (entrancePoint c.origin c.x) c.x c.tilt₁ c.tilt₂ c.tilt₃
      c.n₁ c.n₂ c.n₃ c.gap c.dist
      (lt_trans zero_lt_one h.n₁) (lt_trans zero_lt_one h.n₂)
      (lt_trans zero_lt_one h.n₃) h.gap h.dist
  exact ⟨a,b,d,⟨na,nb,nd,ga,dd,ua,ub,ud,realLaunch c.origin c.x,valid⟩,point⟩

private theorem pointCoord {y : Vec A} {w : Plane} (axis : Bool) (v : T)
    (h : vec (ev v) y = w) :
    (coord axis y).val v = if axis then w.2 else w.1 := by
  cases axis
  · exact congrArg Prod.fst h
  · exact congrArg Prod.snd h

/-- The only assumptions are the five strict hardware inequalities
at the central point. Derivatives are of the actual finite-angle trace. -/
theorem trace_limit (h : c.Regular) (axis : Bool) :
    Tendsto (fun t => deriv (trace c axis t) 0 / t^2)
      (𝓝[>] (0:ℝ)) (𝓝 (vertical (coord axis c.correction) 0)) := by
  obtain ⟨a,b,d,ray,point⟩ := c.actualRays h
  have eq : (fun t s => (coord axis
      (d.next (b.next (a.next (entrancePoint c.origin c.x))))).val (t,s)) =
      c.trace axis := by
    funext t s
    exact pointCoord axis (t,s) (point (t,s))
  rw [← eq]
  exact c.screen_limit h ray axis

#print axioms traceAnalytic
#print axioms actualRays
#print axioms trace_limit
end Wedge.GermJet.Column
end

