import PhysicalFoldTarget
/-! The limiting optical coefficients are rational functions whose
denominators do not vanish at either selected point. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
set_option maxHeartbeats 4000000
set_option maxRecDepth 7000

theorem glass_ne (t : ℝ) (i : Fin 3) : glass (point t) i ≠ 0 := by
  fin_cases i
  · change (4/3:ℝ) ≠ 0; norm_num
  · change (7/5:ℝ) ≠ 0; norm_num
  · change (3/2:ℝ) ≠ 0; norm_num

theorem lever_ne (t : ℝ) (i : Fin 3) : lever (point t) i ≠ 0 :=
  right_ne_zero_of_mul (gain_pos t i).ne'

theorem contrast_ne (t : ℝ) (i : Fin 3) : glass (point t) i - 1 ≠ 0 :=
  left_ne_zero_of_mul (gain_pos t i).ne'

theorem coeff_analytic (t : ℝ) (k : Fin 12) : AnalyticAt ℝ (fun x => coeff x k) (point t) := by
  have x (i : Fin 18) : AnalyticAt ℝ (fun a : Coord => a i) (point t) :=
    (analyticAt_pi_iff (f:=fun (j : Fin 18) (a : Coord) => a j) (e:=point t) (𝕜:=ℝ)).mp
      analyticAt_id i
  have c (u : ℝ) : AnalyticAt ℝ (fun _ : Coord => u) (point t) := analyticAt_const
  have g (i : Fin 3) : AnalyticAt ℝ (fun a => glass a i) (point t) := x (idx i 11)
  have l (i : Fin 3) : AnalyticAt ℝ (fun a => lever a i) (point t) := by
    have a := (c 3).div (x 12) (glass_ne t 1)
    have b := (c 3).div (x 13) (glass_ne t 2)
    unfold lever
    split_ifs
    · exact (x 15).add ((((c 2).mul (x 14)).add a).add b)
    · exact (x 15).add ((x 14).add b)
    · exact (x 15).add (c 0)
  have d (i : Fin 3) : AnalyticAt ℝ (fun a => diagonal a i) (point t) :=
    (c 1).div (((g i).sub (c 1)).mul ((l i).pow 2))
      (mul_ne_zero (contrast_ne t i) (pow_ne_zero 2 (lever_ne t i)))
  have u (i j : Fin 3) : AnalyticAt ℝ (fun a => crossTerm a i j) (point t) :=
    (c 1).div (((l i).mul (g j)).mul (l j))
      (mul_ne_zero (mul_ne_zero (lever_ne t i) (glass_ne t j)) (lever_ne t j))
  have b (i : Fin 3) (j : Fin 18) : AnalyticAt ℝ (fun a => beamTerm a i j) (point t) :=
    (x j).div ((g i).mul (l i)) (mul_ne_zero (glass_ne t i) (lever_ne t i))
  fin_cases k
  · exact d 0
  · exact u 0 1
  · exact d 1
  · exact u 0 2
  · exact u 1 2
  · exact d 2
  · exact b 0 16
  · exact b 1 16
  · exact b 2 16
  · exact b 0 17
  · exact b 1 17
  · exact b 2 17

#print axioms glass_ne
#print axioms lever_ne
#print axioms contrast_ne
#print axioms coeff_analytic
end Wedge.Fold.Physical
