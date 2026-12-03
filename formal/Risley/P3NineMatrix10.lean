import Risley.P3NineNumbers
namespace Risley.P3Nine
open Risley.OpticalRecovery
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
theorem matrix_row_10 : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨10, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨10, by decide⟩ j := by decide +kernel
end Risley.P3Nine
