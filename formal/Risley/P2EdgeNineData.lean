import Risley.P2EdgeNineNumbers
import Risley.P2EdgeNineS000A0Box
import Risley.P2EdgeNineS000A0Point
import Risley.P2EdgeNineS000A1Box
import Risley.P2EdgeNineS000A1Point
import Risley.P2EdgeNineS025A0Box
import Risley.P2EdgeNineS025A0Point
import Risley.P2EdgeNineS025A1Box
import Risley.P2EdgeNineS025A1Point
import Risley.P2EdgeNineS050A0Box
import Risley.P2EdgeNineS050A0Point
import Risley.P2EdgeNineS050A1Box
import Risley.P2EdgeNineS050A1Point
import Risley.P2EdgeNineS075A0Box
import Risley.P2EdgeNineS075A0Point
import Risley.P2EdgeNineS075A1Box
import Risley.P2EdgeNineS075A1Point
import Risley.P2EdgeNineS100A0Box
import Risley.P2EdgeNineS100A0Point
import Risley.P2EdgeNineS100A1Box
import Risley.P2EdgeNineS100A1Point
import Risley.P2EdgeNineS124A0Box
import Risley.P2EdgeNineS124A0Point
import Risley.P2EdgeNineS124A1Box
import Risley.P2EdgeNineS124A1Point
import Risley.P2EdgeNineS149A0Box
import Risley.P2EdgeNineS149A0Point
import Risley.P2EdgeNineS149A1Box
import Risley.P2EdgeNineS149A1Point
import Risley.P2EdgeNineS174A0Box
import Risley.P2EdgeNineS174A0Point
import Risley.P2EdgeNineS174A1Box
import Risley.P2EdgeNineS174A1Point
import Risley.P2EdgeNineS199A0Box
import Risley.P2EdgeNineS199A0Point
import Risley.P2EdgeNineS199A1Box
import Risley.P2EdgeNineS199A1Point
namespace Risley.P2EdgeNine
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def data : Data 14 18 14 where
  box := hardwareBox
  expressions := ![Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 25 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 25 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 50 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 50 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 75 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 75 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 100 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 100 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 124 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 124 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 149 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 149 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 174 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 174 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 199 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 199 ⟨1, by decide⟩]
  values := ![P2EdgeNineS000A0Box.b133, P2EdgeNineS000A1Box.b133, P2EdgeNineS025A0Box.b133, P2EdgeNineS025A1Box.b133, P2EdgeNineS050A0Box.b133, P2EdgeNineS050A1Box.b133, P2EdgeNineS075A0Box.b133, P2EdgeNineS075A1Box.b133, P2EdgeNineS100A0Box.b133, P2EdgeNineS100A1Box.b133, P2EdgeNineS124A0Box.b133, P2EdgeNineS124A1Box.b133, P2EdgeNineS149A0Box.b133, P2EdgeNineS149A1Box.b133, P2EdgeNineS174A0Box.b133, P2EdgeNineS174A1Box.b133, P2EdgeNineS199A0Box.b133, P2EdgeNineS199A1Box.b133]
  gradient := ![P2EdgeNineS000A0Box.gradientBalls, P2EdgeNineS000A1Box.gradientBalls, P2EdgeNineS025A0Box.gradientBalls, P2EdgeNineS025A1Box.gradientBalls, P2EdgeNineS050A0Box.gradientBalls, P2EdgeNineS050A1Box.gradientBalls, P2EdgeNineS075A0Box.gradientBalls, P2EdgeNineS075A1Box.gradientBalls, P2EdgeNineS100A0Box.gradientBalls, P2EdgeNineS100A1Box.gradientBalls, P2EdgeNineS124A0Box.gradientBalls, P2EdgeNineS124A1Box.gradientBalls, P2EdgeNineS149A0Box.gradientBalls, P2EdgeNineS149A1Box.gradientBalls, P2EdgeNineS174A0Box.gradientBalls, P2EdgeNineS174A1Box.gradientBalls, P2EdgeNineS199A0Box.gradientBalls, P2EdgeNineS199A1Box.gradientBalls]
  pointGradient := centerJacobian
  hessian := hessianBounds
  preconditioner := coefficientMatrix
  budget := integerBudget.toBudget
  noise := noiseAllowance
  rounding := roundingBudget
theorem optical_valid : ∀ a, Certified data.box (data.expressions a) (data.values a) := by
  intro a 
  fin_cases a
  · exact P2EdgeNineS000A0Box.optical_enclosure 
  · exact P2EdgeNineS000A1Box.optical_enclosure 
  · exact P2EdgeNineS025A0Box.optical_enclosure 
  · exact P2EdgeNineS025A1Box.optical_enclosure 
  · exact P2EdgeNineS050A0Box.optical_enclosure 
  · exact P2EdgeNineS050A1Box.optical_enclosure 
  · exact P2EdgeNineS075A0Box.optical_enclosure 
  · exact P2EdgeNineS075A1Box.optical_enclosure 
  · exact P2EdgeNineS100A0Box.optical_enclosure 
  · exact P2EdgeNineS100A1Box.optical_enclosure 
  · exact P2EdgeNineS124A0Box.optical_enclosure 
  · exact P2EdgeNineS124A1Box.optical_enclosure 
  · exact P2EdgeNineS149A0Box.optical_enclosure 
  · exact P2EdgeNineS149A1Box.optical_enclosure 
  · exact P2EdgeNineS174A0Box.optical_enclosure 
  · exact P2EdgeNineS174A1Box.optical_enclosure 
  · exact P2EdgeNineS199A0Box.optical_enclosure 
  · exact P2EdgeNineS199A1Box.optical_enclosure 
theorem gradient_valid : ∀ a j, Certified data.box ((data.expressions a).diff j) (data.gradient a j) := by
  intro a j
  fin_cases a
  · exact P2EdgeNineS000A0Box.gradient_enclosures j
  · exact P2EdgeNineS000A1Box.gradient_enclosures j
  · exact P2EdgeNineS025A0Box.gradient_enclosures j
  · exact P2EdgeNineS025A1Box.gradient_enclosures j
  · exact P2EdgeNineS050A0Box.gradient_enclosures j
  · exact P2EdgeNineS050A1Box.gradient_enclosures j
  · exact P2EdgeNineS075A0Box.gradient_enclosures j
  · exact P2EdgeNineS075A1Box.gradient_enclosures j
  · exact P2EdgeNineS100A0Box.gradient_enclosures j
  · exact P2EdgeNineS100A1Box.gradient_enclosures j
  · exact P2EdgeNineS124A0Box.gradient_enclosures j
  · exact P2EdgeNineS124A1Box.gradient_enclosures j
  · exact P2EdgeNineS149A0Box.gradient_enclosures j
  · exact P2EdgeNineS149A1Box.gradient_enclosures j
  · exact P2EdgeNineS174A0Box.gradient_enclosures j
  · exact P2EdgeNineS174A1Box.gradient_enclosures j
  · exact P2EdgeNineS199A0Box.gradient_enclosures j
  · exact P2EdgeNineS199A1Box.gradient_enclosures j
theorem pointGradient_valid : ∀ a j, Certified (pointBox data.box) ((data.expressions a).diff j) (data.pointGradient a j) := by
  have hb : pointBox data.box = P2EdgeNineS000A0Point.box := by
    funext i
    fin_cases i <;> with_unfolding_all rfl
  rw [hb]
  intro a j
  fin_cases a
  · exact P2EdgeNineS000A0Point.gradient_enclosures j
  · exact P2EdgeNineS000A1Point.gradient_enclosures j
  · exact P2EdgeNineS025A0Point.gradient_enclosures j
  · exact P2EdgeNineS025A1Point.gradient_enclosures j
  · exact P2EdgeNineS050A0Point.gradient_enclosures j
  · exact P2EdgeNineS050A1Point.gradient_enclosures j
  · exact P2EdgeNineS075A0Point.gradient_enclosures j
  · exact P2EdgeNineS075A1Point.gradient_enclosures j
  · exact P2EdgeNineS100A0Point.gradient_enclosures j
  · exact P2EdgeNineS100A1Point.gradient_enclosures j
  · exact P2EdgeNineS124A0Point.gradient_enclosures j
  · exact P2EdgeNineS124A1Point.gradient_enclosures j
  · exact P2EdgeNineS149A0Point.gradient_enclosures j
  · exact P2EdgeNineS149A1Point.gradient_enclosures j
  · exact P2EdgeNineS174A0Point.gradient_enclosures j
  · exact P2EdgeNineS174A1Point.gradient_enclosures j
  · exact P2EdgeNineS199A0Point.gradient_enclosures j
  · exact P2EdgeNineS199A1Point.gradient_enclosures j
theorem hessian_valid : ∀ a j k, Certified data.box (((data.expressions a).diff j).diff k) (data.hessian a j k) := by
  intro a j k
  fin_cases a
  · exact P2EdgeNineS000A0Box.hessian_enclosures j k
  · exact P2EdgeNineS000A1Box.hessian_enclosures j k
  · exact P2EdgeNineS025A0Box.hessian_enclosures j k
  · exact P2EdgeNineS025A1Box.hessian_enclosures j k
  · exact P2EdgeNineS050A0Box.hessian_enclosures j k
  · exact P2EdgeNineS050A1Box.hessian_enclosures j k
  · exact P2EdgeNineS075A0Box.hessian_enclosures j k
  · exact P2EdgeNineS075A1Box.hessian_enclosures j k
  · exact P2EdgeNineS100A0Box.hessian_enclosures j k
  · exact P2EdgeNineS100A1Box.hessian_enclosures j k
  · exact P2EdgeNineS124A0Box.hessian_enclosures j k
  · exact P2EdgeNineS124A1Box.hessian_enclosures j k
  · exact P2EdgeNineS149A0Box.hessian_enclosures j k
  · exact P2EdgeNineS149A1Box.hessian_enclosures j k
  · exact P2EdgeNineS174A0Box.hessian_enclosures j k
  · exact P2EdgeNineS174A1Box.hessian_enclosures j k
  · exact P2EdgeNineS199A0Box.hessian_enclosures j k
  · exact P2EdgeNineS199A1Box.hessian_enclosures j k
end Risley.P2EdgeNine
