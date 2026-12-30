import PhysicalFoldNormalize
noncomputable section
open Matrix Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2000000

/-- Rescaling a ninth-order remainder never divides by the speed scale. -/
def pad (s : ℝ) (x : Coord) : Coord := fun i =>
  s ^ (9 - i.val % 9) * x i

theorem pad_zero (x : Coord) : pad 0 x = 0 := by
  funext i
  simp [pad,zero_pow (show 9 - i.val % 9 ≠ 0 by omega)]

theorem correction (time : Fin 9 → ℝ) (s e : ℝ) (x : Coord) :
    outputLinear time s e (pad s x) =
      (e^2 * s^9) • outputLinear time 1 1 x := by
  have hx (i : Fin 9) : xv (pad s x) i = s ^ (9-i.val) * xv x i := by
    simp [xv,pad,Nat.mod_eq_of_lt i.isLt]
  have hy (i : Fin 9) : yv (pad s x) i = s ^ (9-i.val) * yv x i := by
    simp [yv,pad,Nat.mod_eq_of_lt i.isLt]
  have unit (i j : Fin 9) (r : ℝ) :
      (s*time i)^j.val * (s^(9-j.val) * r) = s^9 * ((time i)^j.val * r) := by
    rw [mul_pow]
    have add : s^j.val * s^(9-j.val) = s^9 := by
      rw [← pow_add, Nat.add_sub_of_le (by omega : j.val ≤ 9)]
    rw [← add]
    ring
  funext i
  simp [outputLinear,mulVec,dotProduct,vandermonde_apply,hx,hy,unit,← Finset.mul_sum,mul_assoc]

variable {time : Fin 9 → ℝ}
def invert (d : Function.Injective time) : Nine →L[ℝ] Coord :=
  (LinearEquiv.ofBijective (outputLinear time 1 1)
    ⟨decoder_injective d one_ne_zero one_ne_zero,onto d one_ne_zero one_ne_zero⟩).symm.toLinearMap.toContinuousLinearMap

theorem pad_inverse (d : Function.Injective time) (s e : ℝ) (r : Nine) :
    outputLinear time s e (pad s (invert d r)) = (e^2 * s^9) • r := by
  rw [correction]
  let f := LinearEquiv.ofBijective (outputLinear time 1 1)
    ⟨decoder_injective d one_ne_zero one_ne_zero,onto d one_ne_zero one_ne_zero⟩
  exact congrArg ((e^2 * s^9) • ·) (f.apply_symm_apply r)

#print axioms pad_zero
#print axioms correction
#print axioms pad_inverse
end Wedge.Fold.Physical
