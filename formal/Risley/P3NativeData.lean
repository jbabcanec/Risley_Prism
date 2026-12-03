import Risley.P3NativeNumbers
import Risley.P3NativeS000A0Box
import Risley.P3NativeS000A0Point
import Risley.P3NativeS000A1Box
import Risley.P3NativeS000A1Point
import Risley.P3NativeS017A0Box
import Risley.P3NativeS017A0Point
import Risley.P3NativeS017A1Box
import Risley.P3NativeS017A1Point
import Risley.P3NativeS039A0Box
import Risley.P3NativeS039A0Point
import Risley.P3NativeS039A1Box
import Risley.P3NativeS039A1Point
import Risley.P3NativeS063A0Box
import Risley.P3NativeS063A0Point
import Risley.P3NativeS063A1Box
import Risley.P3NativeS063A1Point
import Risley.P3NativeS088A0Box
import Risley.P3NativeS088A0Point
import Risley.P3NativeS088A1Box
import Risley.P3NativeS088A1Point
import Risley.P3NativeS112A0Box
import Risley.P3NativeS112A0Point
import Risley.P3NativeS112A1Box
import Risley.P3NativeS112A1Point
import Risley.P3NativeS139A0Box
import Risley.P3NativeS139A0Point
import Risley.P3NativeS139A1Box
import Risley.P3NativeS139A1Point
import Risley.P3NativeS167A0Box
import Risley.P3NativeS167A0Point
import Risley.P3NativeS167A1Box
import Risley.P3NativeS167A1Point
import Risley.P3NativeS199A0Box
import Risley.P3NativeS199A0Point
import Risley.P3NativeS199A1Box
import Risley.P3NativeS199A1Point
namespace Risley.P3Native
open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def data : Data 18 18 4 where
  box := hardwareBox
  expressions := ![Risley.PrismChain.axisExpr 3 0 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 0 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 17 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 17 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 39 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 39 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 63 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 63 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 88 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 88 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 112 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 112 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 139 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 139 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 167 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 167 ⟨1, by decide⟩, Risley.PrismChain.axisExpr 3 199 ⟨0, by decide⟩, Risley.PrismChain.axisExpr 3 199 ⟨1, by decide⟩]
  values := ![P3NativeS000A0Box.b190, P3NativeS000A1Box.b190, P3NativeS017A0Box.b190, P3NativeS017A1Box.b190, P3NativeS039A0Box.b190, P3NativeS039A1Box.b190, P3NativeS063A0Box.b190, P3NativeS063A1Box.b190, P3NativeS088A0Box.b190, P3NativeS088A1Box.b190, P3NativeS112A0Box.b190, P3NativeS112A1Box.b190, P3NativeS139A0Box.b190, P3NativeS139A1Box.b190, P3NativeS167A0Box.b190, P3NativeS167A1Box.b190, P3NativeS199A0Box.b190, P3NativeS199A1Box.b190]
  gradient := ![P3NativeS000A0Box.gradientBalls, P3NativeS000A1Box.gradientBalls, P3NativeS017A0Box.gradientBalls, P3NativeS017A1Box.gradientBalls, P3NativeS039A0Box.gradientBalls, P3NativeS039A1Box.gradientBalls, P3NativeS063A0Box.gradientBalls, P3NativeS063A1Box.gradientBalls, P3NativeS088A0Box.gradientBalls, P3NativeS088A1Box.gradientBalls, P3NativeS112A0Box.gradientBalls, P3NativeS112A1Box.gradientBalls, P3NativeS139A0Box.gradientBalls, P3NativeS139A1Box.gradientBalls, P3NativeS167A0Box.gradientBalls, P3NativeS167A1Box.gradientBalls, P3NativeS199A0Box.gradientBalls, P3NativeS199A1Box.gradientBalls]
  pointGradient := centerJacobian
  hessian := hessianBounds
  preconditioner := coefficientMatrix
  budget := integerBudget.toBudget
  noise := noiseAllowance
  rounding := roundingBudget
theorem optical_valid : ∀ a, Certified data.box (data.expressions a) (data.values a) := by
  intro a 
  fin_cases a
  · exact P3NativeS000A0Box.optical_enclosure 
  · exact P3NativeS000A1Box.optical_enclosure 
  · exact P3NativeS017A0Box.optical_enclosure 
  · exact P3NativeS017A1Box.optical_enclosure 
  · exact P3NativeS039A0Box.optical_enclosure 
  · exact P3NativeS039A1Box.optical_enclosure 
  · exact P3NativeS063A0Box.optical_enclosure 
  · exact P3NativeS063A1Box.optical_enclosure 
  · exact P3NativeS088A0Box.optical_enclosure 
  · exact P3NativeS088A1Box.optical_enclosure 
  · exact P3NativeS112A0Box.optical_enclosure 
  · exact P3NativeS112A1Box.optical_enclosure 
  · exact P3NativeS139A0Box.optical_enclosure 
  · exact P3NativeS139A1Box.optical_enclosure 
  · exact P3NativeS167A0Box.optical_enclosure 
  · exact P3NativeS167A1Box.optical_enclosure 
  · exact P3NativeS199A0Box.optical_enclosure 
  · exact P3NativeS199A1Box.optical_enclosure 
theorem gradient_valid : ∀ a j, Certified data.box ((data.expressions a).diff j) (data.gradient a j) := by
  intro a j
  fin_cases a
  · exact P3NativeS000A0Box.gradient_enclosures j
  · exact P3NativeS000A1Box.gradient_enclosures j
  · exact P3NativeS017A0Box.gradient_enclosures j
  · exact P3NativeS017A1Box.gradient_enclosures j
  · exact P3NativeS039A0Box.gradient_enclosures j
  · exact P3NativeS039A1Box.gradient_enclosures j
  · exact P3NativeS063A0Box.gradient_enclosures j
  · exact P3NativeS063A1Box.gradient_enclosures j
  · exact P3NativeS088A0Box.gradient_enclosures j
  · exact P3NativeS088A1Box.gradient_enclosures j
  · exact P3NativeS112A0Box.gradient_enclosures j
  · exact P3NativeS112A1Box.gradient_enclosures j
  · exact P3NativeS139A0Box.gradient_enclosures j
  · exact P3NativeS139A1Box.gradient_enclosures j
  · exact P3NativeS167A0Box.gradient_enclosures j
  · exact P3NativeS167A1Box.gradient_enclosures j
  · exact P3NativeS199A0Box.gradient_enclosures j
  · exact P3NativeS199A1Box.gradient_enclosures j
theorem pointGradient_valid : ∀ a j, Certified (pointBox data.box) ((data.expressions a).diff j) (data.pointGradient a j) := by
  have hb : pointBox data.box = P3NativeS000A0Point.box := by
    funext i
    fin_cases i <;> with_unfolding_all rfl
  rw [hb]
  intro a j
  fin_cases a
  · exact P3NativeS000A0Point.gradient_enclosures j
  · exact P3NativeS000A1Point.gradient_enclosures j
  · exact P3NativeS017A0Point.gradient_enclosures j
  · exact P3NativeS017A1Point.gradient_enclosures j
  · exact P3NativeS039A0Point.gradient_enclosures j
  · exact P3NativeS039A1Point.gradient_enclosures j
  · exact P3NativeS063A0Point.gradient_enclosures j
  · exact P3NativeS063A1Point.gradient_enclosures j
  · exact P3NativeS088A0Point.gradient_enclosures j
  · exact P3NativeS088A1Point.gradient_enclosures j
  · exact P3NativeS112A0Point.gradient_enclosures j
  · exact P3NativeS112A1Point.gradient_enclosures j
  · exact P3NativeS139A0Point.gradient_enclosures j
  · exact P3NativeS139A1Point.gradient_enclosures j
  · exact P3NativeS167A0Point.gradient_enclosures j
  · exact P3NativeS167A1Point.gradient_enclosures j
  · exact P3NativeS199A0Point.gradient_enclosures j
  · exact P3NativeS199A1Point.gradient_enclosures j
theorem hessian_valid : ∀ a j k, Certified data.box (((data.expressions a).diff j).diff k) (data.hessian a j k) := by
  intro a j k
  fin_cases a
  · exact P3NativeS000A0Box.hessian_enclosures j k
  · exact P3NativeS000A1Box.hessian_enclosures j k
  · exact P3NativeS017A0Box.hessian_enclosures j k
  · exact P3NativeS017A1Box.hessian_enclosures j k
  · exact P3NativeS039A0Box.hessian_enclosures j k
  · exact P3NativeS039A1Box.hessian_enclosures j k
  · exact P3NativeS063A0Box.hessian_enclosures j k
  · exact P3NativeS063A1Box.hessian_enclosures j k
  · exact P3NativeS088A0Box.hessian_enclosures j k
  · exact P3NativeS088A1Box.hessian_enclosures j k
  · exact P3NativeS112A0Box.hessian_enclosures j k
  · exact P3NativeS112A1Box.hessian_enclosures j k
  · exact P3NativeS139A0Box.hessian_enclosures j k
  · exact P3NativeS139A1Box.hessian_enclosures j k
  · exact P3NativeS167A0Box.hessian_enclosures j k
  · exact P3NativeS167A1Box.hessian_enclosures j k
  · exact P3NativeS199A0Box.hessian_enclosures j k
  · exact P3NativeS199A1Box.hessian_enclosures j k
end Risley.P3Native
