import CoeffData
import CoeffEval

/-! Identify the second derivative on an arbitrary vector with
entries in the discriminant field, before inserting the null vector. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 18000000
set_option maxRecDepth 7000

def evaluated (t : ℝ) (v : Nat → Co) : Coord := fun i => val t (v i)

theorem quadratic_entries (t : ℝ) (ht : t*t = (disc:ℝ)) (v : Nat → Co) (k : Fin 12) :
    (jets t (evaluated t v) k).dd = value t (ddCoeff v k) := by
  have last (a b c : Jet) : ![a,b,c] 2 = c := rfl
  fin_cases k <;>
    norm_num [ddCoeff,pair,ellD,ellDD] <;>
    simp (disch := exact of_decide_eq_true rfl) only [v_minus ht,v_plus ht,v_mul ht,v_const,vm t ht] <;>
    norm_num [last,evaluated,jets,diagJet,crossJet,beamJet,leverJet,glassJet,Jet.fixed,Jet.over,Jet.times,Jet.plus,Jet.minus,reciprocal,
      v_lift,fadd_n,fadd_d,fsub_n,fsub_d,fmul_n,fmul_d,fdiv_n,fdiv_d,fneg_n,fneg_d,
      Wedge.Minor.index,Wedge.Minor.lever,Wedge.Minor.dlog,Wedge.Minor.Fr.z] <;>
    ring

#print axioms quadratic_entries
end Wedge.Fold.Physical
