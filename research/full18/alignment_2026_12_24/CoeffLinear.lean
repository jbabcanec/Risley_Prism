import CoeffData
import CoeffEval

/-! The seven directional coefficients in each row agree with the
first derivative of the rational optical formula. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 11000000
set_option maxRecDepth 7000

theorem pick_third (a b c : Jet) : ![a,b,c] 2 = c := rfl

#print axioms pick_third

theorem linear_entries (t : ℝ) (ht : t*t = (disc:ℝ)) (v : Coord) (k : Fin 12) :
    (jets t v k).d = ∑ i : Fin 7, value t (dCoeff k i) * v ⟨11+i.val, by omega⟩ := by
  rw [Fin.sum_univ_seven]
  change _ = value t (dCoeff k 0) * v 11 + value t (dCoeff k 1) * v 12 +
    value t (dCoeff k 2) * v 13 + value t (dCoeff k 3) * v 14 +
    value t (dCoeff k 4) * v 15 + value t (dCoeff k 5) * v 16 +
    value t (dCoeff k 6) * v 17
  fin_cases k <;>
    norm_num [pick_third,jets,diagJet,crossJet,beamJet,leverJet,glassJet,Jet.fixed,Jet.over,Jet.times,Jet.plus,Jet.minus,
      dCoeff,pair,v_mul ht,beamD,reciprocal,v_lift,fadd_n,fadd_d,fsub_n,fsub_d,fmul_n,fmul_d,fdiv_n,fdiv_d,fneg_n,fneg_d,
      Wedge.Minor.index,Wedge.Minor.lever,Wedge.Minor.dlog,Wedge.Minor.dc,Wedge.Minor.Fr.z] <;>
    ring

theorem coeff_first (t : ℝ) (ht : t*t = (disc:ℝ)) (v : Coord) (k : Fin 12) :
    HasDerivAt (fun r : ℝ => coeff (point t + r • v) k)
      (∑ i : Fin 7, value t (dCoeff k i) * v ⟨11+i.val, by omega⟩) 0 := by
  rw [← linear_entries t ht v k]
  exact (coeff_fits t v k).first

#print axioms linear_entries
#print axioms coeff_first
end Wedge.Fold.Physical
