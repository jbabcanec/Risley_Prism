import Risley.P3NineNumbers
namespace Risley.P3Nine
open Risley.OpticalRecovery
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
example : slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds (0 : Fin 18) (0 : Fin 18) ≤ integerBudget.toBudget.matrix 0 0 := by decide +kernel
end Risley.P3Nine
