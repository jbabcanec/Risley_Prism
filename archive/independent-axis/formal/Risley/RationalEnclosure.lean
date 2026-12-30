import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Exact rational enclosure rules

Every arithmetic side condition is a proposition over rationals. Thus a
certificate producer is untrusted: Lean can check the proposed bounds without
assuming IEEE rounding, BLAS error bounds, or a trigonometric library contract.
These rules alone do not claim that a complete optical trace has been checked.
-/

namespace Risley.RationalEnclosure

structure Ball where
  mid : ℚ
  rad : ℚ
  deriving DecidableEq, Repr

def Ball.Mem (a : Ball) (x : ℝ) : Prop := |x - (a.mid : ℝ)| ≤ (a.rad : ℝ)

def AddOK (a b c : Ball) : Prop :=
  |a.mid + b.mid - c.mid| + a.rad + b.rad ≤ c.rad

def MulOK (a b c : Ball) : Prop :=
  |a.mid * b.mid - c.mid| + |a.mid| * b.rad + |b.mid| * a.rad + a.rad*b.rad ≤ c.rad

def NegOK (a c : Ball) : Prop := |-a.mid - c.mid| + a.rad ≤ c.rad

def InvOK (a c : Ball) : Prop :=
  0 < a.mid-a.rad ∧ 0 ≤ c.mid-c.rad ∧ 0 ≤ c.rad ∧
    (c.mid-c.rad)*(a.mid+a.rad) ≤ 1 ∧ 1 ≤ (c.mid+c.rad)*(a.mid-a.rad)

def SqrtOK (a c : Ball) : Prop :=
  0 ≤ a.mid-a.rad ∧ 0 ≤ c.mid-c.rad ∧ 0 ≤ c.rad ∧
    (c.mid-c.rad)^2 ≤ a.mid-a.rad ∧ a.mid+a.rad ≤ (c.mid+c.rad)^2

theorem add_sound (a b c : Ball) (x y : ℝ)
    (hx : a.Mem x) (hy : b.Mem y) (h : AddOK a b c) : c.Mem (x+y) := by
  have hc : |(a.mid : ℝ) + b.mid - c.mid| + a.rad + b.rad ≤ c.rad := by
    exact_mod_cast h
  have he : x+y-(c.mid : ℝ) =
      ((a.mid : ℝ)+b.mid-c.mid) + (x-a.mid) + (y-b.mid) := by ring
  unfold Ball.Mem at *
  rw [he]
  exact ((abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)).trans
    ((add_le_add (add_le_add le_rfl hx) hy).trans hc)

theorem neg_sound (a c : Ball) (x : ℝ) (hx : a.Mem x)
    (h : NegOK a c) : c.Mem (-x) := by
  have hc : |-(a.mid : ℝ) - c.mid| + a.rad ≤ c.rad := by exact_mod_cast h
  have he : -x-(c.mid : ℝ) = (-(a.mid : ℝ)-c.mid) - (x-a.mid) := by ring
  unfold Ball.Mem at *
  rw [he]
  exact (abs_sub _ _).trans ((add_le_add le_rfl hx).trans hc)

theorem mul_sound (a b c : Ball) (x y : ℝ)
    (hx : a.Mem x) (hy : b.Mem y) (h : MulOK a b c) : c.Mem (x*y) := by
  have hc : |(a.mid : ℝ)*b.mid-c.mid| + |(a.mid : ℝ)| * b.rad +
      |(b.mid : ℝ)| * a.rad + (a.rad : ℝ)*b.rad ≤ c.rad := by exact_mod_cast h
  unfold Ball.Mem at *
  have har : (0 : ℝ) ≤ a.rad := (abs_nonneg _).trans hx
  have hbr : (0 : ℝ) ≤ b.rad := (abs_nonneg _).trans hy
  have hxy : |(x-(a.mid : ℝ))*(y-b.mid)| ≤ (a.rad : ℝ)*b.rad := by
    rw [abs_mul]
    exact mul_le_mul hx hy (abs_nonneg _) har
  have hax : |(a.mid : ℝ)*(y-b.mid)| ≤ |(a.mid : ℝ)| * b.rad := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hy (abs_nonneg _)
  have hby : |(b.mid : ℝ)*(x-a.mid)| ≤ |(b.mid : ℝ)| * a.rad := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hx (abs_nonneg _)
  have he : x*y-(c.mid : ℝ) = ((a.mid : ℝ)*b.mid-c.mid) +
      (a.mid : ℝ)*(y-b.mid) + (b.mid : ℝ)*(x-a.mid) + (x-a.mid)*(y-b.mid) := by ring
  rw [he]
  have hab := abs_add_le ((a.mid : ℝ)*b.mid-c.mid) ((a.mid : ℝ)*(y-b.mid))
  have habc := abs_add_le (((a.mid : ℝ)*b.mid-c.mid)+(a.mid : ℝ)*(y-b.mid))
    ((b.mid : ℝ)*(x-a.mid))
  have habcd := abs_add_le (((a.mid : ℝ)*b.mid-c.mid)+(a.mid : ℝ)*(y-b.mid)+
    (b.mid : ℝ)*(x-a.mid)) ((x-a.mid)*(y-b.mid))
  linarith

theorem inv_sound (a c : Ball) (x : ℝ) (hx : a.Mem x)
    (h : InvOK a c) : c.Mem x⁻¹ := by
  have hc : (0 : ℝ) < a.mid-a.rad ∧ 0 ≤ (c.mid : ℝ)-c.rad ∧
      0 ≤ (c.rad : ℝ) ∧ ((c.mid : ℝ)-c.rad)*((a.mid : ℝ)+a.rad) ≤ 1 ∧
      1 ≤ ((c.mid : ℝ)+c.rad)*((a.mid : ℝ)-a.rad) := by exact_mod_cast h
  have hx' := abs_le.mp hx
  have hxp : 0 < x := by linarith [hc.1]
  have hroot : x*x⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt hxp)
  have hlo := mul_le_mul_of_nonneg_left (show x ≤ (a.mid : ℝ)+a.rad by linarith)
    hc.2.1
  have hhi := mul_le_mul_of_nonneg_left (show (a.mid : ℝ)-a.rad ≤ x by linarith)
    (show (0 : ℝ) ≤ (c.mid : ℝ)+c.rad by linarith [hc.2.1, hc.2.2.1])
  apply abs_le.mpr
  constructor <;> nlinarith [hc.2.2.2.1, hc.2.2.2.2]

theorem sqrt_sound (a c : Ball) (x : ℝ) (hx : a.Mem x)
    (h : SqrtOK a c) : c.Mem (Real.sqrt x) := by
  have hc : (0 : ℝ) ≤ a.mid-a.rad ∧ 0 ≤ (c.mid : ℝ)-c.rad ∧
      0 ≤ (c.rad : ℝ) ∧ ((c.mid : ℝ)-c.rad)^2 ≤ (a.mid : ℝ)-a.rad ∧
      (a.mid : ℝ)+a.rad ≤ ((c.mid : ℝ)+c.rad)^2 := by exact_mod_cast h
  have hx' := abs_le.mp hx
  have hxp : 0 ≤ x := by linarith [hc.1]
  have hs := Real.sq_sqrt hxp
  have hp := Real.sqrt_nonneg x
  apply abs_le.mpr
  constructor <;> nlinarith [hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2]

def SinSmallOK (x : ℚ) (c : Ball) : Prop :=
  |x| ≤ 1 ∧ |x-x^3/6-c.mid| + |x|^5/100 ≤ c.rad

def CosSmallOK (x : ℚ) (c : Ball) : Prop :=
  |x| ≤ 1 ∧ |1-x^2/2-c.mid| + |x|^4*(5/96) ≤ c.rad

theorem sin_small_sound (x : ℚ) (c : Ball) (h : SinSmallOK x c) :
    c.Mem (Real.sin (x : ℝ)) := by
  have hx : |(x : ℝ)| ≤ 1 := by exact_mod_cast h.1
  have hc : |(x : ℝ)-(x : ℝ)^3/6-c.mid|+|(x : ℝ)|^5/100 ≤ c.rad := by
    exact_mod_cast h.2
  have hb := Real.sin_bound hx
  have ht := abs_sub_le (Real.sin (x : ℝ)) ((x : ℝ)-(x : ℝ)^3/6) (c.mid : ℝ)
  unfold Ball.Mem
  linarith

theorem cos_small_sound (x : ℚ) (c : Ball) (h : CosSmallOK x c) :
    c.Mem (Real.cos (x : ℝ)) := by
  have hx : |(x : ℝ)| ≤ 1 := by exact_mod_cast h.1
  have hc : |1-(x : ℝ)^2/2-c.mid|+|(x : ℝ)|^4*(5/96) ≤ c.rad := by
    have hh : 96 * |1-x^2/2-c.mid| + 5 * |x|^4 ≤ 96*c.rad := by
      linarith [h.2]
    have hh' : 96 * |1-(x : ℝ)^2/2-c.mid| + 5 * |(x : ℝ)|^4 ≤ 96*(c.rad : ℝ) := by
      exact_mod_cast hh
    linarith
  have hb := Real.cos_bound hx
  have ht := abs_sub_le (Real.cos (x : ℝ)) (1-(x : ℝ)^2/2) (c.mid : ℝ)
  unfold Ball.Mem
  linarith

def LiftOK (a reference c : Ball) : Prop :=
  |reference.mid-c.mid|+reference.rad+a.rad ≤ c.rad

theorem sin_lift_sound (a reference c : Ball) (x : ℝ) (hx : a.Mem x)
    (href : reference.Mem (Real.sin (a.mid : ℝ))) (h : LiftOK a reference c) :
    c.Mem (Real.sin x) := by
  have hc : |(reference.mid : ℝ)-c.mid|+reference.rad+a.rad ≤ c.rad := by
    exact_mod_cast h
  have h₁ := Real.abs_sin_sub_sin_le x (a.mid : ℝ)
  have h₂ := abs_sub_le (Real.sin x) (Real.sin (a.mid : ℝ)) (reference.mid : ℝ)
  have h₃ := abs_sub_le (Real.sin x) (reference.mid : ℝ) (c.mid : ℝ)
  unfold Ball.Mem at *
  linarith

theorem cos_lift_sound (a reference c : Ball) (x : ℝ) (hx : a.Mem x)
    (href : reference.Mem (Real.cos (a.mid : ℝ))) (h : LiftOK a reference c) :
    c.Mem (Real.cos x) := by
  have hc : |(reference.mid : ℝ)-c.mid|+reference.rad+a.rad ≤ c.rad := by
    exact_mod_cast h
  have h₁ := Real.abs_cos_sub_cos_le x (a.mid : ℝ)
  have h₂ := abs_sub_le (Real.cos x) (Real.cos (a.mid : ℝ)) (reference.mid : ℝ)
  have h₃ := abs_sub_le (Real.cos x) (reference.mid : ℝ) (c.mid : ℝ)
  unfold Ball.Mem at *
  linarith

def piBall : Ball := ⟨3141592653589793238465/10^21, 6/10^21⟩

theorem pi_sound : piBall.Mem Real.pi := by
  unfold Ball.Mem piBall
  norm_num
  apply abs_le.mpr
  have hlo := Real.pi_gt_d20
  have hhi := Real.pi_lt_d20
  constructor <;> linarith

end Risley.RationalEnclosure
