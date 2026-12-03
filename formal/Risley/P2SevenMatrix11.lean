import Risley.P2SevenNumbers
namespace Risley.P2Seven
open Risley.OpticalRecovery
set_option maxRecDepth 100000
set_option maxHeartbeats 0
theorem matrix_row_11 : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨11, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨11, by decide⟩ j := by decide +kernel
end Risley.P2Seven
