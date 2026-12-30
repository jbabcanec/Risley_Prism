import Risley.P2SevenNumbers
import Risley.P2SevenS000A0Box
import Risley.P2SevenS000A0Point
import Risley.P2SevenS000A1Box
import Risley.P2SevenS000A1Point
import Risley.P2SevenS033A0Box
import Risley.P2SevenS033A0Point
import Risley.P2SevenS033A1Box
import Risley.P2SevenS033A1Point
import Risley.P2SevenS066A0Box
import Risley.P2SevenS066A0Point
import Risley.P2SevenS066A1Box
import Risley.P2SevenS066A1Point
import Risley.P2SevenS100A0Box
import Risley.P2SevenS100A0Point
import Risley.P2SevenS100A1Box
import Risley.P2SevenS100A1Point
import Risley.P2SevenS133A0Box
import Risley.P2SevenS133A0Point
import Risley.P2SevenS133A1Box
import Risley.P2SevenS133A1Point
import Risley.P2SevenS166A0Box
import Risley.P2SevenS166A0Point
import Risley.P2SevenS166A1Box
import Risley.P2SevenS166A1Point
import Risley.P2SevenS199A0Box
import Risley.P2SevenS199A0Point
import Risley.P2SevenS199A1Box
import Risley.P2SevenS199A1Point
namespace Risley.P2Seven
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def data : Data 14 14 12 where
  box := hardwareBox
  expressions := ![Risley.PrismChain.axisExpr 2 0 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 0 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 33 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 33 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 66 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 66 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 100 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 100 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 133 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 133 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 166 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 166 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 2 199 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 2 199 ⟨1, by decide⟩]
  values := ![P2SevenS000A0Box.b133, P2SevenS000A1Box.b133, P2SevenS033A0Box.b133, P2SevenS033A1Box.b133, P2SevenS066A0Box.b133, P2SevenS066A1Box.b133, P2SevenS100A0Box.b133, P2SevenS100A1Box.b133, P2SevenS133A0Box.b133, P2SevenS133A1Box.b133, P2SevenS166A0Box.b133, P2SevenS166A1Box.b133, P2SevenS199A0Box.b133, P2SevenS199A1Box.b133]
  gradient := ![P2SevenS000A0Box.gradientBalls, P2SevenS000A1Box.gradientBalls, P2SevenS033A0Box.gradientBalls, P2SevenS033A1Box.gradientBalls, P2SevenS066A0Box.gradientBalls, P2SevenS066A1Box.gradientBalls, P2SevenS100A0Box.gradientBalls, P2SevenS100A1Box.gradientBalls, P2SevenS133A0Box.gradientBalls, P2SevenS133A1Box.gradientBalls, P2SevenS166A0Box.gradientBalls, P2SevenS166A1Box.gradientBalls, P2SevenS199A0Box.gradientBalls, P2SevenS199A1Box.gradientBalls]
  pointGradient := centerJacobian
  hessian := hessianBounds
  preconditioner := coefficientMatrix
  budget := integerBudget.toBudget
  noise := noiseAllowance
  rounding := roundingBudget
theorem optical_valid : ∀ a, Certified data.box (data.expressions a) (data.values a) := by
  intro a 
  fin_cases a
  · exact P2SevenS000A0Box.optical_enclosure 
  · exact P2SevenS000A1Box.optical_enclosure 
  · exact P2SevenS033A0Box.optical_enclosure 
  · exact P2SevenS033A1Box.optical_enclosure 
  · exact P2SevenS066A0Box.optical_enclosure 
  · exact P2SevenS066A1Box.optical_enclosure 
  · exact P2SevenS100A0Box.optical_enclosure 
  · exact P2SevenS100A1Box.optical_enclosure 
  · exact P2SevenS133A0Box.optical_enclosure 
  · exact P2SevenS133A1Box.optical_enclosure 
  · exact P2SevenS166A0Box.optical_enclosure 
  · exact P2SevenS166A1Box.optical_enclosure 
  · exact P2SevenS199A0Box.optical_enclosure 
  · exact P2SevenS199A1Box.optical_enclosure 
theorem gradient_valid : ∀ a j, Certified data.box ((data.expressions a).diff j) (data.gradient a j) := by
  intro a j
  fin_cases a
  · exact P2SevenS000A0Box.gradient_enclosures j
  · exact P2SevenS000A1Box.gradient_enclosures j
  · exact P2SevenS033A0Box.gradient_enclosures j
  · exact P2SevenS033A1Box.gradient_enclosures j
  · exact P2SevenS066A0Box.gradient_enclosures j
  · exact P2SevenS066A1Box.gradient_enclosures j
  · exact P2SevenS100A0Box.gradient_enclosures j
  · exact P2SevenS100A1Box.gradient_enclosures j
  · exact P2SevenS133A0Box.gradient_enclosures j
  · exact P2SevenS133A1Box.gradient_enclosures j
  · exact P2SevenS166A0Box.gradient_enclosures j
  · exact P2SevenS166A1Box.gradient_enclosures j
  · exact P2SevenS199A0Box.gradient_enclosures j
  · exact P2SevenS199A1Box.gradient_enclosures j
theorem pointGradient_valid : ∀ a j, Certified (pointBox data.box) ((data.expressions a).diff j) (data.pointGradient a j) := by
  have hb : pointBox data.box = P2SevenS000A0Point.box := by
    funext i
    fin_cases i <;> with_unfolding_all rfl
  rw [hb]
  intro a j
  fin_cases a
  · exact P2SevenS000A0Point.gradient_enclosures j
  · exact P2SevenS000A1Point.gradient_enclosures j
  · exact P2SevenS033A0Point.gradient_enclosures j
  · exact P2SevenS033A1Point.gradient_enclosures j
  · exact P2SevenS066A0Point.gradient_enclosures j
  · exact P2SevenS066A1Point.gradient_enclosures j
  · exact P2SevenS100A0Point.gradient_enclosures j
  · exact P2SevenS100A1Point.gradient_enclosures j
  · exact P2SevenS133A0Point.gradient_enclosures j
  · exact P2SevenS133A1Point.gradient_enclosures j
  · exact P2SevenS166A0Point.gradient_enclosures j
  · exact P2SevenS166A1Point.gradient_enclosures j
  · exact P2SevenS199A0Point.gradient_enclosures j
  · exact P2SevenS199A1Point.gradient_enclosures j
theorem hessian_valid : ∀ a j k, Certified data.box (((data.expressions a).diff j).diff k) (data.hessian a j k) := by
  intro a j k
  fin_cases a
  · exact P2SevenS000A0Box.hessian_enclosures j k
  · exact P2SevenS000A1Box.hessian_enclosures j k
  · exact P2SevenS033A0Box.hessian_enclosures j k
  · exact P2SevenS033A1Box.hessian_enclosures j k
  · exact P2SevenS066A0Box.hessian_enclosures j k
  · exact P2SevenS066A1Box.hessian_enclosures j k
  · exact P2SevenS100A0Box.hessian_enclosures j k
  · exact P2SevenS100A1Box.hessian_enclosures j k
  · exact P2SevenS133A0Box.hessian_enclosures j k
  · exact P2SevenS133A1Box.hessian_enclosures j k
  · exact P2SevenS166A0Box.hessian_enclosures j k
  · exact P2SevenS166A1Box.hessian_enclosures j k
  · exact P2SevenS199A0Box.hessian_enclosures j k
  · exact P2SevenS199A1Box.hessian_enclosures j k
end Risley.P2Seven
