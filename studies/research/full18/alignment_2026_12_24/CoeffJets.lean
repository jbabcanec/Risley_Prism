import CoeffLinear
import CoeffBend

/-! Evaluation on the unscaled right null vector of the fold
matrix supplies the second derivative used in transversality. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 4000000
set_option maxRecDepth 7000

theorem coeff_second (t : ℝ) (ht : t*t = (disc:ℝ)) (k : Fin 12) :
    HasDerivAt (deriv (fun r : ℝ => coeff (point t + r • right t) k))
      (value t (ddCoeff R k)) 0 := by
  rw [← quadratic_entries t ht R k]
  exact (coeff_fits t (right t) k).second

#print axioms coeff_second
end Wedge.Fold.Physical
