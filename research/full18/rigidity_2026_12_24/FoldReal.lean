import FoldArithmetic
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

/-! Transport integer identities to both real branches. -/
noncomputable section
namespace Wedge.Fold
open Wedge.Minor
set_option maxHeartbeats 1800000

def val (t : ℝ) (p : Co) := (p.a : ℝ) + p.b*t
def value (t : ℝ) (x : Q) := val t x.num / x.den

variable (t : ℝ)
theorem vz : val t 0 = 0 := by
  change ((0:Int) : ℝ) + (0:Int)*t = 0
  simp

theorem vi (m : Int) : val t (ic m) = (m : ℝ) := by simp [val,ic]

theorem va (p q : Co) : val t (p+q) = val t p + val t q := by
  change ((p.a+q.a : Int) : ℝ) + ((p.b+q.b : Int) : ℝ)*t = _
  simp only [val,Int.cast_add]
  ring

theorem vs (p q : Co) : val t (p-q) = val t p - val t q := by
  change ((p.a + -q.a : Int) : ℝ) + ((p.b + -q.b : Int) : ℝ)*t = _
  simp only [val,Int.cast_add,Int.cast_neg]
  ring

theorem vm (ht : t*t = (disc : ℝ)) (p q : Co) : val t (p*q) = val t p * val t q := by
  change ((p.a*q.a+disc*p.b*q.b : Int) : ℝ) + ((p.a*q.b+p.b*q.a : Int) : ℝ)*t = _
  simp only [val,Int.cast_add,Int.cast_mul,← ht]
  ring

theorem vne (ht : t*t = (disc : ℝ)) (p : Co) (ok : norm p ≠ 0) : val t p ≠ 0 := by
  have h : (norm p : ℝ) ≠ 0 := by exact_mod_cast ok
  have e : (norm p : ℝ) = val t p * (p.a - p.b*t) := by
    simp only [val,norm,Int.cast_sub,Int.cast_mul,← ht]
    ring
  exact left_ne_zero_of_mul (e ▸ h)

theorem vtotal (m : Nat) (f : Nat → Co) :
    val t (sumN m f) = sumN m (fun i => val t (f i)) := by
  induction m with
  | zero => exact vz _
  | succ m ih => rw [sumN, sumN, va, ih]

theorem vmatch (ht : t*t = (disc : ℝ)) (q : Q) (v : Co) (d : Int)
    (ok : matchQ q v d = true) :
    q.den ≠ 0 ∧ d ≠ 0 ∧ value t q * d = val t v := by
  simp only [matchQ, Bool.and_eq_true,bne_iff_ne,decide_eq_true_eq] at ok
  have h := congrArg (val t) ok.2
  rw [vm _ ht,vm _ ht,vi,vi] at h
  have den : (q.den : ℝ) ≠ 0 := by exact_mod_cast ok.1.1
  refine ⟨ok.1.1,ok.1.2,?_⟩
  rw [value,div_mul_eq_mul_div,h,mul_div_cancel_right₀ _ den]

theorem roots (ht : t*t = (disc : ℝ)) :
    0 < value t u ∧
    (A : ℝ)*value t u^2 + B*value t u + C = 0 ∧
    2*(A : ℝ)*value t u + B ≠ 0 := by
  have ha : (0:ℝ) < A := by exact_mod_cast positive.1
  have hb : (B:ℝ) < 0 := by exact_mod_cast positive.2.1
  have hd : (0:ℝ) < disc := by exact_mod_cast positive.2.2.1
  have hsmall : (disc:ℝ) < (B:ℝ)*B := by exact_mod_cast positive.2.2.2
  have hval : value t u = (-(B:ℝ)+t)/(2*A) := by simp [value,val,u]
  rw [hval]
  have eq : (disc:ℝ) = (B:ℝ)*B-4*A*C := by simp [disc]
  have nz : (A : ℝ) ≠ 0 := ha.ne'
  refine ⟨div_pos ?_ (by positivity),?_,?_⟩
  · by_contra! h
    nlinarith
  · field_simp
    nlinarith
  · have ne : t ≠ 0 := by intro e; rw [e,zero_mul] at ht; exact hd.ne ht
    rw [mul_div_cancel₀ _ (by positivity : (2:ℝ)*A ≠ 0)]
    simpa using ne

theorem two_roots : ∃ t₁ t₂ : ℝ, t₁*t₁ = (disc:ℝ) ∧ t₂*t₂ = (disc:ℝ) ∧
    value t₁ u ≠ value t₂ u := by
  have hd : (0:ℝ) < disc := by exact_mod_cast positive.2.2.1
  have ha : (0:ℝ) < A := by exact_mod_cast positive.1
  let x := Real.sqrt disc
  have hx : 0 < x := Real.sqrt_pos.mpr hd
  have he : x*x = (disc:ℝ) := Real.mul_self_sqrt hd.le
  refine ⟨x,-x,he,by rw [neg_mul_neg,he],?_⟩
  simp only [value,val,u,Int.cast_one,one_mul, Int.cast_neg, Int.cast_mul]
  intro h
  have d : ((2 : Int) : ℝ) * A ≠ 0 := by positivity
  have m := (div_left_inj' d).mp h
  linarith

#print axioms roots
#print axioms two_roots
#print axioms vmatch
end Wedge.Fold
