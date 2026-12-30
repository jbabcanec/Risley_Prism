import PhysicalFoldChart
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.Terminal
set_option maxHeartbeats 900000
set_option maxRecDepth 6000

variable (t : ℝ)
theorem air_cont : Continuous air := by
  unfold air dot q
  fun_prop
theorem angular_cont (i : Fin 3) : Continuous (fun w => angular w i) := by
  unfold angular
  fun_prop
theorem air_pos : 0 < air (center t) := by simp [air,center,q,dot]
theorem horiz_pos (i : Fin 3) : 0 < horizontal (center t) i := by simp [horizontal,center]
theorem radial_pos (i : Fin 3) : 0 < radial (center t) i :=
  div_pos (mul_pos (horiz_pos t i) (by positivity)) (gain_pos t i)

theorem ratio_cont (i : Fin 3) :
    ContinuousAt (fun w => ratio w i) (center t) := by
  have hc : Continuous (fun w => horizontal w i) := by unfold horizontal; fun_prop
  have hv : Continuous (fun w => vertical w i) := by unfold vertical; fun_prop
  exact hv.continuousAt.div hc.continuousAt (horiz_pos t i).ne'

theorem gain_cont (i : Fin 3) :
    ContinuousAt (fun w : Full => gain w.2 i) (center t) := by
  have h₁ : (center t).2 12 ≠ 0 := show (7/5:ℝ) ≠ 0 by norm_num
  have h₂ : (center t).2 13 ≠ 0 := show (3/2:ℝ) ≠ 0 by norm_num
  unfold gain glass lever
  split_ifs <;> fun_prop (disch := assumption)

theorem radial_cont (i : Fin 3) :
    ContinuousAt (fun w => radial w i) (center t) := by
  have h := ratio_cont t i
  apply ContinuousAt.div _ (gain_cont t i) (gain_pos t i).ne'
  unfold horizontal
  fun_prop

theorem length_cont : ContinuousAt (fun w : Full => length0 w.2) (center t) := by
  have h₀ : (center t).2 11 ≠ 0 := show (4/3:ℝ) ≠ 0 by norm_num
  have h₁ : (center t).2 12 ≠ 0 := show (7/5:ℝ) ≠ 0 by norm_num
  have h₂ : (center t).2 13 ≠ 0 := show (3/2:ℝ) ≠ 0 by norm_num
  unfold length0
  fun_prop (disch := assumption)

theorem pack_cont : ContinuousAt pack (center t) := by
  have beamc (j : Plane → ℝ) (hj : Continuous j) :
      ContinuousAt (fun w => arctan (j (q w) / Real.sqrt (air w))) (center t) := by
    have ha := air_cont
    have hq : Continuous q := by unfold q; fun_prop
    have nz := (Real.sqrt_pos.mpr (air_pos t)).ne'
    exact Real.continuous_arctan.continuousAt.comp ((hj.comp hq).continuousAt.div ha.continuousAt.sqrt nz)
  have os : ContinuousAt (fun w => (native w).offset) (center t) := by
    have hl := length_cont t
    simp only [native,q]
    fun_prop
  have speed (i : Fin 3) : ContinuousAt (fun w => ((native w).rotor i).speed) (center t) := by
    simp only [native,angular]
    fun_prop
  have tilt (i : Fin 3) : ContinuousAt (fun w => ((native w).rotor i).wedge) (center t) := by
    have hc := radial_cont t i
    simp only [native]
    fun_prop
  have phase (i : Fin 3) : ContinuousAt (fun w => ((native w).rotor i).phase) (center t) := by
    have hc := ratio_cont t i
    exact Real.continuous_arctan.continuousAt.comp hc
  have index (i : Fin 3) : ContinuousAt (fun w => ((native w).rotor i).glass) (center t) := by
    simp only [native,glass]
    fun_prop
  apply continuousAt_pi.mpr
  intro i
  fin_cases i
  · exact speed 0
  · exact speed 1
  · exact speed 2
  · exact tilt 0
  · exact tilt 1
  · exact tilt 2
  · exact phase 0
  · exact phase 1
  · exact phase 2
  · exact index 0
  · exact index 1
  · exact index 2
  · exact (continuous_apply (15 : Fin 18)).continuousAt.comp continuousAt_snd
  · exact (continuous_apply (14 : Fin 18)).continuousAt.comp continuousAt_snd
  · exact beamc Prod.fst continuous_fst
  · exact beamc Prod.snd continuous_snd
  · exact os.fst
  · exact os.snd

theorem pack_near (time : Fin 9 → ℝ) :
    ∀ᶠ w in 𝓝 (center t), pack w ∈ Record.domain time ∧ 0 < air w :=
  ((pack_cont t).eventually ((Record.finiteChart time).1.eventually_mem (center_mem t time))).and
    (air_cont.continuousAt.eventually (lt_mem_nhds (air_pos t)))

#print axioms radial_cont
#print axioms pack_cont
#print axioms pack_near
end Wedge.Fold.Physical
