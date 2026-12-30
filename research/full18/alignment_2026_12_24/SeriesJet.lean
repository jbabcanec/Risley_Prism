import PhysicalFoldTarget
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas

/-! Normalized derivatives of one real variable. Multiplication
uses the Cauchy product, including its two endpoint terms. -/
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

def term (f : ℝ → ℝ) (n : ℕ) := iteratedDeriv n f 0 / n.factorial

variable {f g : ℝ → ℝ} (n : ℕ)
@[simp] theorem start (f : ℝ → ℝ) : term f 0 = f 0 := by simp [term]
theorem term_const (c : ℝ) : term (fun _ => c) n = if n = 0 then c else 0 := by
  by_cases h : n = 0
  · simp [h]
  · simp [term,iteratedDeriv_const,h]

theorem plus (a : AnalyticAt ℝ f 0) (b : AnalyticAt ℝ g 0) :
    term (fun z => f z + g z) n = term f n + term g n := by
  unfold term
  rw [show (fun z => f z + g z) = f+g from rfl,
    iteratedDeriv_add a.contDiffAt b.contDiffAt,add_div]

theorem times (a : AnalyticAt ℝ f 0) (c : ℝ) :
    term (fun z => c * f z) n = c * term f n := by
  unfold term
  rw [iteratedDeriv_const_mul c a.contDiffAt,mul_div_assoc]

theorem minus (a : AnalyticAt ℝ f 0) (b : AnalyticAt ℝ g 0) :
    term (fun z => f z - g z) n = term f n - term g n := by
  unfold term
  rw [show (fun z => f z - g z) = f-g from rfl,
    iteratedDeriv_sub a.contDiffAt b.contDiffAt,sub_div]

theorem product (a : AnalyticAt ℝ f 0) (b : AnalyticAt ℝ g 0) :
    term (fun z => f z * g z) n =
      ∑ m ∈ Finset.range (n+1), term f m * term g (n-m) := by
  unfold term
  rw [show (fun z => f z * g z) = f*g from rfl,
    iteratedDeriv_mul a.contDiffAt b.contDiffAt,Finset.sum_div]
  apply Finset.sum_congr rfl
  intro m hm
  have fact : (n.choose m : ℝ) * m.factorial * (n-m).factorial = n.factorial := by
    exact_mod_cast Nat.choose_mul_factorial_mul_factorial (Nat.le_of_lt_succ (Finset.mem_range.mp hm))
  have pos (j : ℕ) : (j.factorial : ℝ) ≠ 0 := by positivity
  field_simp
  linear_combination iteratedDeriv m f 0 * iteratedDeriv (n-m) g 0 * fact

theorem shift (a : AnalyticAt ℝ f 0) :
    term (fun z => z * f z) (n+1) = term f n := by
  change term (fun z => id z * f z) (n+1) = _
  rw [product _ (f:=id) analyticAt_id a,Finset.sum_eq_single 1]
  · simp [term,iteratedDeriv_id]
  · intro i _ h
    simp [term,iteratedDeriv_id,h]
  · simp

theorem step_term (f : ℝ → ℝ) :
    term f (n+1) = term (deriv f) n / (n+1:ℝ) := by
  simp only [term,iteratedDeriv_succ',Nat.factorial_succ,Nat.cast_mul,Nat.cast_add,
    Nat.cast_one]
  field_simp

#print axioms plus
#print axioms times
#print axioms minus
#print axioms product
#print axioms shift
#print axioms step_term
end Wedge.Fold.Physical.SeriesCheck
