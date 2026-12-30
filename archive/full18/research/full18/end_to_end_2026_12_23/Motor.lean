import MotorDefs
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/- The tick parameter x equals n times the normalized physical time. The
   drive is periodic up to one integer winding in each moving motor, and
   the actual spot repeats. The static first element has zero wedge angle. -/
namespace PhaseScan
open Real
variable {n turns : ℕ} {a : ℤ → ℝ}

theorem pair_wedge_bound : 0.32222 ≤ tan (π/10) := by
  have h5 : √5 ≤ (2.24:ℝ) := by
    nlinarith only [sq_sqrt (by norm_num : (0:ℝ) ≤ 5)]
  have hc : cos (2*(π/10)) ≤ 0.81 := by
    rw [show 2*(π/10)=π/5 by ring,cos_pi_div_five]
    linarith only [h5]
  rw [cos_two_mul'] at hc
  have hp := cos_pos_of_mem_Ioo (x := π/10)
    ⟨by linarith only [pi_pos],by linarith only [pi_pos]⟩
  have hs := sin_nonneg_of_nonneg_of_le_pi (x := π/10)
    (by linarith only [pi_pos]) (by linarith only [pi_pos])
  have hsq : (0.32222*cos (π/10))^2 ≤ sin (π/10)^2 := by
    linarith only [hc,cos_sq_add_sin_sq (π/10)]
  rw [tan_eq_sin_div_cos,le_div_iff₀ hp]
  nlinarith only [hsq,hs]

theorem pair_december {T : Type*} (t u : T → ℝ) : (Pair.train t u).December := by
  have h₁ : 0 ≤ tan (π/90) := by
    rw [tan_eq_sin_div_cos]
    exact div_nonneg
      (sin_nonneg_of_nonneg_of_le_pi (by linarith only [pi_pos]) (by linarith only [pi_pos]))
      (cos_pos_of_mem_Ioo ⟨by linarith only [pi_pos],by linarith only [pi_pos]⟩).le
  refine ⟨pair_prior t u,?_,?_,?_,?_,?_,?_,?_⟩
  all_goals norm_num [Pair.train,Pair.first,Pair.second,Pair.third,Pair.r,Pair.v]
  all_goals linarith only [h₁,pair_wedge_bound]

theorem cmd_close (step : ∀ i, |a (i+1)-a i| ≤ 1) {x : ℝ} {j : ℤ}
    (h : |x-j| ≤ 1/2) : |cmdLine a x-a j| ≤ 33/64 := by
  have h₁ : |cmdLine a x-tickLine a x| ≤ 1/64 := (quartic_tick_bounds step).2 x
  have h₂ := (tickLine_nonexpanding step x j).trans h
  rw [tickLine_knots] at h₂
  linarith only [h₁,h₂,abs_sub_le (cmdLine a x) (tickLine a x) (a j)]

theorem cmd_period (per : ∀ i, a (i+↑(n*turns))=a i) (x : ℝ) :
    cmdLine a (x+↑n*↑turns) = cmdLine a x := by
  have h := smooth_tick_period quarticTick (tickLine_period per) x
  simpa only [cmdLine,Int.cast_natCast,Int.cast_mul,Nat.cast_mul] using h

private theorem phase_bounds (hn : 0<n) (step : ∀ i, |a (i+1)-a i| ≤ 1)
    (per : ∀ i, a (i+↑(n*turns))=a i) (base σ : ℝ) (hs : |σ| = 1) :
    PhaseOK turns (driveTurn (cmdLine a) n base σ) := by
  have hN : 0 < (n:ℝ) := by exact_mod_cast hn
  have hline : UnitTick (cmdLine a) := (quartic_tick_bounds step).1
  exact ⟨fun _ _ h => drive_speed_envelope hN hline hs h,
    fun _ _ d => drive_instantaneous_speed hN hline hs d,
    fun _ => drive_winding (cmd_period per)⟩

private theorem phase_second (hn : 0<n) :
    motorPhase n (Pair.train (ct n) (cu n a)).β =
      driveTurn (cmdLine a) n (-1/4) 1 := by
  have hN : 0 < (n:ℝ) := by exact_mod_cast hn
  have hπ := Real.pi_pos
  funext x
  simp only [motorPhase,Pair.train,ct,cu,driveTurn]
  field_simp
  ring

private theorem phase_third (hn : 0<n) :
    motorPhase n (Pair.train (ct n) (cu n a)).γ =
      driveTurn (cmdLine a) n (1/4) (-1) := by
  have hN : 0 < (n:ℝ) := by exact_mod_cast hn
  have hπ := Real.pi_pos
  funext x
  simp only [motorPhase,Pair.train,ct,cu,driveTurn]
  field_simp
  ring

theorem motor_closed (hn : 0<n) (per : ∀ i, a (i+↑(n*turns))=a i) (x : ℝ) :
    (Pair.train (ct n) (cu n a)).trace (x+(n*turns:ℕ)) =
    (Pair.train (ct n) (cu n a)).trace x := by
  have hN : 0 < (n:ℝ) := by exact_mod_cast hn
  have ht : ct n (x+(n*turns:ℕ)) = ct n x+turns*(2*π) := by
    unfold ct
    rw [Nat.cast_mul]
    field_simp
  have hu : cu n a (x+(n*turns:ℕ)) = cu n a x := by
    unfold cu
    rw [Nat.cast_mul,cmd_period per]
  rw [pair_trace,pair_trace,ht,hu]
  simp only [Pair.rotate,cos_add_nat_mul_two_pi,sin_add_nat_mul_two_pi]

theorem motor_ok (hn : 0<n) (ht : 0<turns) (step : ∀ i, |a (i+1)-a i| ≤ 1)
    (per : ∀ i, a (i+↑(n*turns))=a i) : MotorOK n turns a where
  hn := hn
  ht := ht
  limits := pair_december _ _
  count := pair_count _ _
  transmits := pair_guards _ _
  fixed := fun _ => rfl
  second := by
    rw [phase_second hn]
    exact phase_bounds hn step per _ _ (by norm_num)
  third := by
    rw [phase_third hn]
    exact phase_bounds hn step per _ _ (by norm_num)
  closes := motor_closed hn per

end PhaseScan

#print axioms PhaseScan.pair_wedge_bound
#print axioms PhaseScan.pair_december
#print axioms PhaseScan.cmd_close
#print axioms PhaseScan.cmd_period
#print axioms PhaseScan.motor_closed
#print axioms PhaseScan.motor_ok
