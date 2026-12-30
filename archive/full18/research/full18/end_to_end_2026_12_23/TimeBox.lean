import Motor
import Cyclic
import TrigCells

/- The integer replay table represents all ticks, including negative ones
   at the closing seam. One full table period spans an integer number of
   optical turns. -/
namespace PhaseScan
open Real

private theorem scaled_cone {m k : ℤ} {y : ℝ} (hm : 0<m) (hk : |k| ≤ m)
    (hy : |y-k| ≤ 33/64) : TrigOK (2*π*y/m) (cone k m) := by
  have hp : (0:ℝ) < m := by exact_mod_cast hm
  apply trig_cone hm hk
  rw [← sub_div,← mul_sub,abs_div,abs_mul,abs_of_pos Real.two_pi_pos,abs_of_pos hp]
  calc
    _ ≤ 2*π*(33/64)/m :=
      div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hy Real.two_pi_pos.le) hp.le
    _ = _ := by ring

theorem time_cone {n m : ℕ} {x : ℝ} {j : ℤ} (hn : 0<n) (hm : 0<m)
    (h : |x-j| ≤ 1/2) :
    TrigOK (ct n x) (cone (cyclic (n*m) j % n : ℕ) n) := by
  obtain ⟨t,ht⟩ := cyclic_lift hn hm j
  let k := cyclic (n*m) j % n
  have hk : |(k:ℤ)| ≤ (n:ℤ) := by
    rw [abs_of_nonneg (Int.natCast_nonneg k)]
    exact_mod_cast (Nat.mod_lt (cyclic (n*m) j) hn).le
  have hy : |x-(n:ℝ)*t-((k:ℤ):ℝ)| ≤ 33/64 := by
    rw [Int.cast_natCast,show x-(n:ℝ)*t-k = x-j by rw [ht]; unfold k; ring]
    linarith only [h]
  have hp : (0:ℝ)<n := by exact_mod_cast hn
  have hh := scaled_cone (by exact_mod_cast hn : (0:ℤ)<n) hk hy
  rw [Int.cast_natCast,show 2*π*(x-n*t)/(n:ℝ) = ct n x-t*(2*π) by
    unfold ct
    field_simp] at hh
  simpa only [TrigOK,sin_sub_int_mul_two_pi,cos_sub_int_mul_two_pi,k] using hh

theorem control_cone {n m : ℕ} {z : ℕ → ℤ} {x : ℝ} {j : ℤ}
    (hn : 0<n)
    (step : ∀ i, |replaySeq (n*m) z (i+1)-replaySeq (n*m) z i| ≤ 1)
    (hz : |z (cyclic (n*m) j)| ≤ 5*(n:ℤ)) (h : |x-j| ≤ 1/2) :
    TrigOK (cu n (replaySeq (n*m) z) x) (cone (z (cyclic (n*m) j)) (5*n)) := by
  have hd : (0:ℤ) < 5*n := by positivity
  have hc := scaled_cone hd hz (cmd_close step h)
  simpa only [cu,Int.cast_mul,Int.cast_ofNat,Int.cast_natCast] using hc

end PhaseScan

#print axioms PhaseScan.time_cone
#print axioms PhaseScan.control_cone
