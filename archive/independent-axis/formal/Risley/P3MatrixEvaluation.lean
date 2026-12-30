import Risley.P3NineNumbers
/- Diagnostic computation only: this declares no proof or axiom. -/
namespace Risley.P3Nine
open Risley.OpticalRecovery
set_option maxRecDepth 100000
set_option maxHeartbeats 0
#eval decide (slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds (0 : Fin 18) (0 : Fin 18) ≤ integerBudget.toBudget.matrix 0 0)
end Risley.P3Nine
