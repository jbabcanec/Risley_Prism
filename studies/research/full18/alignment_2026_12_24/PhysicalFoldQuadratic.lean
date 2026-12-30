import PhysicalFoldCancel
import PhysicalFoldOrders
import PhysicalFoldOne

/-! Actual second-order divisibility and analytic expansion through
eight powers of scaled time, with an analytic ninth-order remainder. -/
noncomputable section
open Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 1600000

variable {t : ℝ}

theorem quadratic (t : ℝ) :
    ∃ H : Full → Plane, AnalyticAt ℝ H (center t) ∧
      ∀ᶠ w in 𝓝 (center t), single w = w.1.2^2 • H w := by
  obtain ⟨g,ag,first⟩ := split_single t
  have eq : Tendsto eraseE (𝓝 (center t)) (𝓝 (center t)) :=
    eraseE.continuous.tendsto (center t)
  have z : ∀ᶠ w in 𝓝 (center t), g (eraseE w) = 0 := by
    filter_upwards [eq.eventually ag.eventually_analyticAt,eq.eventually first.eventually_nhds,
      cancellation_near t] with w h e d
    have l : Tendsto (line w) (𝓝 0) (𝓝 (eraseE w)) := (line_analytic w 0).continuousAt
    have c : ContinuousAt (fun u => g (line w u)) 0 := h.continuousAt.tendsto.comp l
    have r : HasDerivAt (fun u => single (line w u)) (g (eraseE w)) 0 := by
      apply (axis_slope c).congr_of_eventuallyEq
      exact l.eventually e
    exact r.unique d
  obtain ⟨H,hH,second⟩ := split_amp ag z
  refine ⟨H,hH,?_⟩
  filter_upwards [first,second] with w a b
  rw [a,b,smul_smul,pow_two]

def Actual (t : ℝ) (H : Full → Plane) (C : ℕ → Full → Plane)
    (R : Full → Plane) (P : Series) : Prop :=
  AnalyticAt ℝ H (center t) ∧
  (∀ᶠ w in 𝓝 (center t), single w = w.1.2^2 • H w) ∧
  SpeedSeries t H 9 C R ∧ HasFPowerSeriesAt (assemble C) P (center t)

theorem actual (t : ℝ) : ∃ H C R P, Actual t H C R P := by
  obtain ⟨H,h,e⟩ := quadratic t
  obtain ⟨C,R,s⟩ := speed_series h 9
  obtain ⟨P,p⟩ := assemble_analytic s.1
  exact ⟨H,C,R,P,h,e,s,p⟩

theorem expansion_identity {H C R P} (a : Actual t H C R P) :
    ∀ᶠ w in 𝓝 (center t), single w =
      outputLinear unitTime w.1.1 w.1.2 (assemble C w) 0 + (w.1.2^2 * w.1.1^9) • R w := by
  filter_upwards [a.2.1,a.2.2.1.2.2.2] with w hw he
  rw [hw,he,smul_add,smul_smul,assemble_output]

def MatchJet (t : ℝ) (P : Series) : Prop :=
  (∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) ∧
    P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t

theorem of_matched (matched : ∀ H C R P, Actual t H C R P → MatchJet t P) : OneExpansion t := by
  obtain ⟨H,C,R,P,a⟩ := actual t
  refine ⟨assemble C,R,P,a.2.2.2,a.2.2.1.2.1,?_,expansion_identity a,matched H C R P a⟩
  intro τ w
  funext i
  simp only [assemble,a.2.2.1.2.2.1]

#print axioms quadratic
#print axioms actual
#print axioms expansion_identity
#print axioms of_matched
end Wedge.Fold.Physical
