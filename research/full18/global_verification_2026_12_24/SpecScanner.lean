import SpecOptics
import RealReadout
import FiniteChart

/-! The specialization maps for the native 18-parameter scanner. -/
noncomputable section
namespace Wedge.Specialization
open Wedge.AnalyticOptics Wedge.Identification Wedge.Readout Wedge.Readout.RealClock
open Filter Topology
set_option maxHeartbeats 800000

abbrev Params := Record.Parameters
abbrev domain17 := Record.domain (Record.clock20 17)
def initial (x : Params) := (Record.snapshot (Record.unpack x) 0).one
def scanner : ScannerMap Params where
  native := Record.unpack
  record := Record.trace (Record.clock20 17)
  beam x := ⟨(initial x).q,(initial x).H,Real.sqrt (initial x).air⟩

private theorem castAt {x : Params} {f : Params → ℝ} (h : AnalyticAt ℝ f x) :
    AnalyticAt ℝ (fun y => (f y : ℂ)) x :=
  (Complex.ofRealCLM.analyticAt (f x)).comp (f:=f) h

private theorem coord {x : Params} {f : Params → ℝ × ℝ}
    (h : AnalyticAt ℝ f x) (b : Bool) :
    AnalyticAt ℝ (fun y => component (f y) b) x := by
  cases b
  · exact analyticAt_fst.comp h
  · exact analyticAt_snd.comp h

theorem output_analytic (i : Fin 34) :
    AnalyticOnNhd ℝ (fun x => output scanner x i) domain17 := by
  intro x hx
  have h := (analyticAt_pi_iff (f := fun j y => Record.trace (Record.clock20 17) y j)
    (e:=x) (𝕜:=ℝ)).mp (Record.chart17.2 x hx)
  exact castAt (coord (h ⟨i.val/2,by omega⟩) (i.val % 2 == 1))

private theorem tangent {x : Params} {f : Params → ℝ}
    (h : AnalyticAt ℝ f x) (p : Record.Principal (f x)) :
    AnalyticAt ℝ (fun y => Real.tan (f y)) x := by
  have hs := Real.analyticAt_sin.comp h
  have hc := Real.analyticAt_cos.comp h
  have e : (fun y => Real.tan (f y)) = ((Real.sin ∘ f)/(Real.cos ∘ f)) := by
    funext y
    exact Real.tan_eq_sin_div_cos _
  rw [e]
  exact hs.div hc (Real.cos_pos_of_mem_Ioo p).ne'

private theorem phaseVector {x : Params} {a b : Params → ℝ}
    (ha : AnalyticAt ℝ a x) (hb : AnalyticAt ℝ b x) :
    AnalyticAt ℝ (fun y => times (a y) (circle (b y))) x :=
  (ha.mul (Real.analyticAt_cos.comp hb)).prod (ha.mul (Real.analyticAt_sin.comp hb))

theorem invariant_analytic (j : Coordinate) :
    AnalyticOnNhd ℝ (fun x => invariant december scanner x j) domain17 := by
  intro x hx
  have h := Record.unpackAnalytic x
  have k (c : ℝ) : AnalyticAt ℝ (fun _ : Params => c) x := analyticAt_const
  have v := (hx.strict 0).v₁
  have air : 0 < (initial x).air := v.incident
  have glass : 0 < (initial x).glass := v.inside
  have q : AnalyticAt ℝ (fun y => (initial y).q) x :=
    (Record.snapshotAnalytic h hx.chart 0).q
  have d := dotAnalytic q q
  apply castAt (f:=fun y => read december scanner y j)
  cases j with
  | first i b =>
    exact coord (phaseVector (tangent (h.tilt i) (hx.chart.wedge i)) (h.phase i)) b
  | following i b =>
    have a : AnalyticAt ℝ (fun y => ((Record.unpack y).rotor i).phase +
        stepAngle ((Record.unpack y).rotor i).speed) x :=
      (h.phase i).add (((k (2*Real.pi)).mul (h.speed i)).div (k 20) (by norm_num))
    change AnalyticAt ℝ (fun y => component
      (turn (clock ((Record.unpack y).rotor i).speed)
        (times (Real.tan ((Record.unpack y).rotor i).wedge)
          (circle ((Record.unpack y).rotor i).phase))) b) x
    simp only [clockAdvance]
    exact coord (phaseVector (tangent (h.tilt i) (hx.chart.wedge i)) a) b
  | index i => exact (h.index i).mul (h.index i)
  | distance => exact h.distance
  | gap => exact h.spacing
  | point b =>
    have z := sqrtAnalytic ((k 1).sub d) air
    have s := insideAnalytic q z (Real.sqrt_pos.mpr air).ne'
    exact coord (advanceAnalytic h.offset (k 6) s) b
  | slope b =>
    have z := sqrtAnalytic (((h.index 0).mul (h.index 0)).sub d) glass
    exact coord (insideAnalytic q z (Real.sqrt_pos.mpr glass).ne') b

#print axioms output_analytic
#print axioms invariant_analytic
end Wedge.Specialization
end
