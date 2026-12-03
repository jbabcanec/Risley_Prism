import Risley.P2EdgeNineNumbers
namespace Risley.P2EdgeNine
open Risley.OpticalRecovery
set_option maxRecDepth 100000
set_option maxHeartbeats 0
theorem matrix_row_1 : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨1, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨1, by decide⟩ j := by decide +kernel
end Risley.P2EdgeNine
