import SeriesColumns
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

theorem linearX (k : ℕ) (h : k < 9) (j : Fin 11) :
    term (fun z => colX z j) k = rat (linear k j.val) := by
  simp only [linear,show k / 9 = 0 by omega,show k % 9 = k by omega]
  fin_cases j
  · by_cases z : k = 0 <;> simp [colX,term_const,z]
  · by_cases z : k = 0 <;> simp [colX,term_const,z]
  · exact (co_si 0 k).1
  · exact (co_si 1 k).1
  · exact (co_si 2 k).1
  · exact (negate k (asi 0)).trans ((congrArg Neg.neg (co_si 0 k).2).trans (negative _).symm)
  · exact (negate k (asi 1)).trans ((congrArg Neg.neg (co_si 1 k).2).trans (negative _).symm)
  · exact (negate k (asi 2)).trans ((congrArg Neg.neg (co_si 2 k).2).trans (negative _).symm)
  · change term (fun z => -(z * secondW 0 z)) k =
      rat (if k = 0 then Fr.z 0 else -wave 1 (k-1) 0)
    rw [negate k (f:=fun z => z * secondW 0 z) (analyticAt_id.mul (asnd 0))]
    rw [delayed _ (asnd 0)]
    split <;> simp [(wave_terms 0 (k-1)).2]
  · change term (fun z => -(z * secondW 1 z)) k =
      rat (if k = 0 then Fr.z 0 else -wave 1 (k-1) 1)
    rw [negate k (f:=fun z => z * secondW 1 z) (analyticAt_id.mul (asnd 1))]
    rw [delayed _ (asnd 1)]
    split <;> simp [(wave_terms 1 (k-1)).2]
  · change term (fun z => -(z * secondW 2 z)) k =
      rat (if k = 0 then Fr.z 0 else -wave 1 (k-1) 2)
    rw [negate k (f:=fun z => z * secondW 2 z) (analyticAt_id.mul (asnd 2))]
    rw [delayed _ (asnd 2)]
    split <;> simp [(wave_terms 2 (k-1)).2]

#print axioms linearX

theorem linearY (k : ℕ) (h : k < 9) (j : Fin 11) :
    term (fun z => colY z j) k = rat (linear (k+9) j.val) := by
  simp only [linear,show (k+9) / 9 = 1 by omega,show (k+9) % 9 = k by omega]
  fin_cases j
  · by_cases z : k = 0 <;> simp [colY,term_const,z]
  · by_cases z : k = 0 <;> simp [colY,term_const,z]
  · exact (co_si 0 k).2
  · exact (co_si 1 k).2
  · exact (co_si 2 k).2
  · exact (co_si 0 k).1
  · exact (co_si 1 k).1
  · exact (co_si 2 k).1
  · change term (fun z => z * firstW 0 z) k =
      rat (if k = 0 then Fr.z 0 else wave 0 (k-1) 0)
    rw [delayed _ (af 0)]
    split <;> simp [(wave_terms 0 (k-1)).1]
  · change term (fun z => z * firstW 1 z) k =
      rat (if k = 0 then Fr.z 0 else wave 0 (k-1) 1)
    rw [delayed _ (af 1)]
    split <;> simp [(wave_terms 1 (k-1)).1]
  · change term (fun z => z * firstW 2 z) k =
      rat (if k = 0 then Fr.z 0 else wave 0 (k-1) 2)
    rw [delayed _ (af 2)]
    split <;> simp [(wave_terms 2 (k-1)).1]

#print axioms linearY
end Wedge.Fold.Physical.SeriesCheck
