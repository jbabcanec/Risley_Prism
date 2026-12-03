import Risley.P3NineNumbers
import Risley.P3NineS000A0Box
import Risley.P3NineS000A0Point
import Risley.P3NineS000A1Box
import Risley.P3NineS000A1Point
import Risley.P3NineS017A0Box
import Risley.P3NineS017A0Point
import Risley.P3NineS017A1Box
import Risley.P3NineS017A1Point
import Risley.P3NineS039A0Box
import Risley.P3NineS039A0Point
import Risley.P3NineS039A1Box
import Risley.P3NineS039A1Point
import Risley.P3NineS063A0Box
import Risley.P3NineS063A0Point
import Risley.P3NineS063A1Box
import Risley.P3NineS063A1Point
import Risley.P3NineS088A0Box
import Risley.P3NineS088A0Point
import Risley.P3NineS088A1Box
import Risley.P3NineS088A1Point
import Risley.P3NineS112A0Box
import Risley.P3NineS112A0Point
import Risley.P3NineS112A1Box
import Risley.P3NineS112A1Point
import Risley.P3NineS139A0Box
import Risley.P3NineS139A0Point
import Risley.P3NineS139A1Box
import Risley.P3NineS139A1Point
import Risley.P3NineS167A0Box
import Risley.P3NineS167A0Point
import Risley.P3NineS167A1Box
import Risley.P3NineS167A1Point
import Risley.P3NineS199A0Box
import Risley.P3NineS199A0Point
import Risley.P3NineS199A1Box
import Risley.P3NineS199A1Point
namespace Risley.P3Nine
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def data : Data 18 18 3 where
  box := hardwareBox
  expressions := ![Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 17 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 17 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 39 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 39 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 63 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 63 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 88 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 88 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 112 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 112 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 139 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 139 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 167 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 167 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 199 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩]
  values := ![P3NineS000A0Box.b190, P3NineS000A1Box.b190, P3NineS017A0Box.b190, P3NineS017A1Box.b190, P3NineS039A0Box.b190, P3NineS039A1Box.b190, P3NineS063A0Box.b190, P3NineS063A1Box.b190, P3NineS088A0Box.b190, P3NineS088A1Box.b190, P3NineS112A0Box.b190, P3NineS112A1Box.b190, P3NineS139A0Box.b190, P3NineS139A1Box.b190, P3NineS167A0Box.b190, P3NineS167A1Box.b190, P3NineS199A0Box.b190, P3NineS199A1Box.b190]
  gradient := ![P3NineS000A0Box.gradientBalls, P3NineS000A1Box.gradientBalls, P3NineS017A0Box.gradientBalls, P3NineS017A1Box.gradientBalls, P3NineS039A0Box.gradientBalls, P3NineS039A1Box.gradientBalls, P3NineS063A0Box.gradientBalls, P3NineS063A1Box.gradientBalls, P3NineS088A0Box.gradientBalls, P3NineS088A1Box.gradientBalls, P3NineS112A0Box.gradientBalls, P3NineS112A1Box.gradientBalls, P3NineS139A0Box.gradientBalls, P3NineS139A1Box.gradientBalls, P3NineS167A0Box.gradientBalls, P3NineS167A1Box.gradientBalls, P3NineS199A0Box.gradientBalls, P3NineS199A1Box.gradientBalls]
  pointGradient := centerJacobian
  hessian := hessianBounds
  preconditioner := coefficientMatrix
  budget := integerBudget.toBudget
  noise := noiseAllowance
  rounding := roundingBudget
theorem optical_valid : ∀ a, Certified data.box (data.expressions a) (data.values a) := by
  intro a 
  fin_cases a
  · exact P3NineS000A0Box.optical_enclosure 
  · exact P3NineS000A1Box.optical_enclosure 
  · exact P3NineS017A0Box.optical_enclosure 
  · exact P3NineS017A1Box.optical_enclosure 
  · exact P3NineS039A0Box.optical_enclosure 
  · exact P3NineS039A1Box.optical_enclosure 
  · exact P3NineS063A0Box.optical_enclosure 
  · exact P3NineS063A1Box.optical_enclosure 
  · exact P3NineS088A0Box.optical_enclosure 
  · exact P3NineS088A1Box.optical_enclosure 
  · exact P3NineS112A0Box.optical_enclosure 
  · exact P3NineS112A1Box.optical_enclosure 
  · exact P3NineS139A0Box.optical_enclosure 
  · exact P3NineS139A1Box.optical_enclosure 
  · exact P3NineS167A0Box.optical_enclosure 
  · exact P3NineS167A1Box.optical_enclosure 
  · exact P3NineS199A0Box.optical_enclosure 
  · exact P3NineS199A1Box.optical_enclosure 
theorem gradient_valid : ∀ a j, Certified data.box ((data.expressions a).diff j) (data.gradient a j) := by
  intro a j
  fin_cases a
  · exact P3NineS000A0Box.gradient_enclosures j
  · exact P3NineS000A1Box.gradient_enclosures j
  · exact P3NineS017A0Box.gradient_enclosures j
  · exact P3NineS017A1Box.gradient_enclosures j
  · exact P3NineS039A0Box.gradient_enclosures j
  · exact P3NineS039A1Box.gradient_enclosures j
  · exact P3NineS063A0Box.gradient_enclosures j
  · exact P3NineS063A1Box.gradient_enclosures j
  · exact P3NineS088A0Box.gradient_enclosures j
  · exact P3NineS088A1Box.gradient_enclosures j
  · exact P3NineS112A0Box.gradient_enclosures j
  · exact P3NineS112A1Box.gradient_enclosures j
  · exact P3NineS139A0Box.gradient_enclosures j
  · exact P3NineS139A1Box.gradient_enclosures j
  · exact P3NineS167A0Box.gradient_enclosures j
  · exact P3NineS167A1Box.gradient_enclosures j
  · exact P3NineS199A0Box.gradient_enclosures j
  · exact P3NineS199A1Box.gradient_enclosures j
theorem pointGradient_valid : ∀ a j, Certified (pointBox data.box) ((data.expressions a).diff j) (data.pointGradient a j) := by
  have hb : pointBox data.box = P3NineS000A0Point.box := by
    funext i
    fin_cases i <;> with_unfolding_all rfl
  rw [hb]
  intro a j
  fin_cases a
  · exact P3NineS000A0Point.gradient_enclosures j
  · exact P3NineS000A1Point.gradient_enclosures j
  · exact P3NineS017A0Point.gradient_enclosures j
  · exact P3NineS017A1Point.gradient_enclosures j
  · exact P3NineS039A0Point.gradient_enclosures j
  · exact P3NineS039A1Point.gradient_enclosures j
  · exact P3NineS063A0Point.gradient_enclosures j
  · exact P3NineS063A1Point.gradient_enclosures j
  · exact P3NineS088A0Point.gradient_enclosures j
  · exact P3NineS088A1Point.gradient_enclosures j
  · exact P3NineS112A0Point.gradient_enclosures j
  · exact P3NineS112A1Point.gradient_enclosures j
  · exact P3NineS139A0Point.gradient_enclosures j
  · exact P3NineS139A1Point.gradient_enclosures j
  · exact P3NineS167A0Point.gradient_enclosures j
  · exact P3NineS167A1Point.gradient_enclosures j
  · exact P3NineS199A0Point.gradient_enclosures j
  · exact P3NineS199A1Point.gradient_enclosures j
theorem hessian_valid : ∀ a j k, Certified data.box (((data.expressions a).diff j).diff k) (data.hessian a j k) := by
  intro a j k
  fin_cases a
  · exact P3NineS000A0Box.hessian_enclosures j k
  · exact P3NineS000A1Box.hessian_enclosures j k
  · exact P3NineS017A0Box.hessian_enclosures j k
  · exact P3NineS017A1Box.hessian_enclosures j k
  · exact P3NineS039A0Box.hessian_enclosures j k
  · exact P3NineS039A1Box.hessian_enclosures j k
  · exact P3NineS063A0Box.hessian_enclosures j k
  · exact P3NineS063A1Box.hessian_enclosures j k
  · exact P3NineS088A0Box.hessian_enclosures j k
  · exact P3NineS088A1Box.hessian_enclosures j k
  · exact P3NineS112A0Box.hessian_enclosures j k
  · exact P3NineS112A1Box.hessian_enclosures j k
  · exact P3NineS139A0Box.hessian_enclosures j k
  · exact P3NineS139A1Box.hessian_enclosures j k
  · exact P3NineS167A0Box.hessian_enclosures j k
  · exact P3NineS167A1Box.hessian_enclosures j k
  · exact P3NineS199A0Box.hessian_enclosures j k
  · exact P3NineS199A1Box.hessian_enclosures j k
end Risley.P3Nine
