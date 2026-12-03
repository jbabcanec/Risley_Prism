import Risley.P3NativeNumbers
namespace Risley.P3Native
open Risley.OpticalRecovery
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
theorem matrix_row_13 : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨13, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨13, by decide⟩ j := by decide +kernel
end Risley.P3Native
