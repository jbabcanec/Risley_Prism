import SeriesSpin
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

theorem pairX (k : ℕ) (i j : Fin 3) :
    term (fun z => (wavePair z i j).1) k = rat (conv 0 k i.val j.val (k+1)) := by
  change term (fun z => firstW j z * firstW i z) k = _
  rw [show (fun z => firstW j z * firstW i z) = fun z => firstW i z * firstW j z from
    funext fun _ => mul_comm _ _,product _ (af i) (af j),conv_eval]
  exact Finset.sum_congr rfl fun m _ => congrArg₂ (· * ·) (wave_terms i m).1 (wave_terms j _).1

theorem pairY (k : ℕ) (i j : Fin 3) :
    term (fun z => (wavePair z i j).2) k = rat (conv 1 k i.val j.val (k+1)) := by
  change term (fun z => firstW j z * secondW i z) k = _
  rw [show (fun z => firstW j z * secondW i z) = fun z => secondW i z * firstW j z from
    funext fun _ => mul_comm _ _,product _ (asnd i) (af j),conv_eval]
  exact Finset.sum_congr rfl fun m _ => congrArg₂ (· * ·) (wave_terms i m).2 (wave_terms j _).1

def wx (z : ℝ) (i : Fin 12) := (response z i).1
def wy (z : ℝ) (i : Fin 12) := (response z i).2

theorem awx (i : Fin 12) : AnalyticAt ℝ (fun z => wx z i) 0 := by
  fin_cases i
  · exact (af 0).mul (af 0)
  · exact (af 1).mul (af 0)
  · exact (af 1).mul (af 1)
  · exact (af 2).mul (af 0)
  · exact (af 2).mul (af 1)
  · exact (af 2).mul (af 2)
  · exact af 0
  · exact af 1
  · exact af 2
  · exact analyticAt_const
  · exact analyticAt_const
  · exact analyticAt_const

theorem wx_term (k : ℕ) (h : k < 9) (i : Fin 12) :
    -term (fun z => wx z i) k = rat (weight k i.val) := by
  simp only [weight,show k / 9 = 0 by omega,show k % 9 = k by omega]
  fin_cases i
  · exact (congrArg Neg.neg (pairX k 0 0)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairX k 0 1)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairX k 1 1)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairX k 0 2)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairX k 1 2)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairX k 2 2)).trans (negative _).symm
  · exact (congrArg Neg.neg (wave_terms 0 k).1).trans (negative _).symm
  · exact (congrArg Neg.neg (wave_terms 1 k).1).trans (negative _).symm
  · exact (congrArg Neg.neg (wave_terms 2 k).1).trans (negative _).symm
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]

#print axioms awx
#print axioms wx_term
theorem awy (i : Fin 12) : AnalyticAt ℝ (fun z => wy z i) 0 := by
  fin_cases i
  · exact (af 0).mul (asnd 0)
  · exact (af 1).mul (asnd 0)
  · exact (af 1).mul (asnd 1)
  · exact (af 2).mul (asnd 0)
  · exact (af 2).mul (asnd 1)
  · exact (af 2).mul (asnd 2)
  · exact analyticAt_const
  · exact analyticAt_const
  · exact analyticAt_const
  · exact af 0
  · exact af 1
  · exact af 2

theorem wy_term (k : ℕ) (h : k < 9) (i : Fin 12) :
    -term (fun z => wy z i) k = rat (weight (k+9) i.val) := by
  simp only [weight,show (k+9) / 9 = 1 by omega,show (k+9) % 9 = k by omega]
  fin_cases i
  · exact (congrArg Neg.neg (pairY k 0 0)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairY k 0 1)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairY k 1 1)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairY k 0 2)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairY k 1 2)).trans (negative _).symm
  · exact (congrArg Neg.neg (pairY k 2 2)).trans (negative _).symm
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]
  · change -term (fun _ => 0) k = rat (Fr.z 0); simp [term_const]
  · exact (congrArg Neg.neg (wave_terms 0 k).1).trans (negative _).symm
  · exact (congrArg Neg.neg (wave_terms 1 k).1).trans (negative _).symm
  · exact (congrArg Neg.neg (wave_terms 2 k).1).trans (negative _).symm

#print axioms awy
#print axioms wy_term
end Wedge.Fold.Physical.SeriesCheck
