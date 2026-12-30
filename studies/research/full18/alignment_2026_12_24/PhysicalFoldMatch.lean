import PhysicalFoldPrediction
import PhysicalFoldDirectional
import PhysicalFoldRows
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 1600000

variable {t : ℝ} {H : Full → Plane} {C : ℕ → Full → Plane} {R' : Full → Plane} {P : Series}

theorem line_agreement (a : Actual t H C R' P) (p : Predicts t) (v : Coord) (i : Idx) :
    (fun r : ℝ => assemble C (0,point t + r • v) i) =ᶠ[𝓝 0]
      (fun r : ℝ => prediction t (point t + r • v) i) := by
  have c : Continuous (fun r : ℝ => point t + r • v) := by fun_prop
  have e : Tendsto (fun r : ℝ => point t + r • v) (𝓝 0) (𝓝 (point t)) := by
    simpa only [zero_smul,add_zero] using c.tendsto 0
  filter_upwards [e.eventually (assemble_near a p)] with r hr
  exact hr i

theorem match_first (a : Actual t H C R' P) (p : Predicts t)
    (h : ∀ v k, HasDerivAt (rayCoeff t v k) (coeffVelocity t v k) 0) (v : Coord) :
    P 1 (fun _ => liftDir v) = (raw t).mulVec v := by
  funext i
  have eq := line_agreement a p v i
  exact (spatial_coefficients a.2.2.2 v i).1.unique
    ((prediction_first t v i (h v)).congr_of_eventuallyEq eq)

theorem match_second (a : Actual t H C R' P) (p : Predicts t)
    (h : ∀ k, HasDerivAt (deriv (rayCoeff t (right t) k)) (value t (ddCoeff R k)) 0) :
    P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t := by
  have q (i : Idx) : 2 * (P 2 (fun _ => liftDir (right t))) i = secondVector t i := by
    have eq := (line_agreement a p (right t) i).deriv
    exact (spatial_coefficients a.2.2.2 (right t) i).2.unique
      ((prediction_second t i h).congr_of_eventuallyEq eq)
  have u : liftDir (tangent t) = (pivot:ℝ)⁻¹ • liftDir (right t) := by
    simp [liftDir,tangent]
  rw [u,(P 2).map_smul_univ (fun _ => (pivot:ℝ)⁻¹) (fun _ => liftDir (right t))]
  funext i
  simp only [Finset.prod_const,Finset.card_univ,Fintype.card_fin,Pi.smul_apply,smul_eq_mul]
  rw [← q]
  ring

theorem of_prediction (p : Predicts t)
    (h₁ : ∀ v k, HasDerivAt (rayCoeff t v k) (coeffVelocity t v k) 0)
    (h₂ : ∀ k, HasDerivAt (deriv (rayCoeff t (right t) k)) (value t (ddCoeff R k)) 0) :
    OneExpansion t := by
  apply of_matched
  intro H C R' P a
  exact ⟨match_first a p h₁,match_second a p h₂⟩

#print axioms line_agreement
#print axioms match_first
#print axioms match_second
#print axioms of_prediction
end Wedge.Fold.Physical
