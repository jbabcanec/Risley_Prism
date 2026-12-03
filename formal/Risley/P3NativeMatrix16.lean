import Risley.P3NativeNumbers
namespace Risley.P3Native
open Risley.OpticalRecovery
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
theorem matrix_row_16 : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨16, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨16, by decide⟩ j := by decide +kernel
end Risley.P3Native
