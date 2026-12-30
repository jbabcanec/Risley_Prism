import SeriesJet
import LowerDivision
noncomputable section
open Filter Topology Real
namespace Wedge.Fold.Physical.SeriesCheck
open Wedge.AnalyticOptics Wedge.Minor
set_option maxHeartbeats 3000000
set_option maxRecDepth 6000

theorem add_terms {ι : Type} [Fintype ι] {f : ι → ℝ → ℝ} (n : ℕ)
    (a : ∀ i, AnalyticAt ℝ (f i) 0) :
    term (fun z => ∑ i, f i z) n = ∑ i, term (f i) n := by
  have eq : (fun z => ∑ i, f i z) = ∑ i, f i := by ext; simp
  simp only [eq,term,iteratedDeriv_sum (f:=f) (n:=n) (fun i _ => (a i).contDiffAt),
    Finset.sum_div]

theorem expansion {f : ℝ → ℝ} (a : AnalyticAt ℝ f 0) (n : ℕ) :
    ∃ R : ℝ → ℝ, ContinuousAt R 0 ∧
      ∀ᶠ z in 𝓝 (0:ℝ), f z = (∑ i ∈ Finset.range n, z^i * term f i) + z^n * R z := by
  induction n generalizing f with
  | zero => exact ⟨f,a.continuousAt,Eventually.of_forall fun _ => by simp⟩
  | succ n ih =>
    obtain ⟨g,b,e⟩ := Hadamard.analytic_difference a 0 (by simp) (by simp) 1
      (ContinuousLinearMap.id ℝ ℝ) (by simp) (by simp)
    have h : f =ᶠ[𝓝 0] (fun z => f 0 + z * g z) := by
      filter_upwards [e] with z hz
      change f z - f 0 = z * g z at hz
      exact sub_eq_iff_eq_add'.mp hz
    have pos (i : ℕ) : term f (i+1) = term g i := by
      have t : term f (i+1) = term (fun z => f 0 + z * g z) (i+1) := by
        unfold term
        rw [h.iteratedDeriv_eq]
      rw [t,plus _ (g:=fun z => z * g z) analyticAt_const (analyticAt_id.mul b),term_const,shift _ b,
        if_neg (Nat.succ_ne_zero _),zero_add]
    obtain ⟨R,c,d⟩ := ih b
    refine ⟨R,c,?_⟩
    filter_upwards [h,d] with z hz dz
    rw [hz,dz,Finset.sum_range_succ',start,pow_zero,one_mul]
    simp only [pos,pow_succ, mul_add,Finset.mul_sum]
    simp only [← mul_assoc,show ∀ j : ℕ, z * z^j = z^j * z from fun _ => mul_comm _ _]
    ring

#print axioms add_terms
#print axioms expansion
end Wedge.Fold.Physical.SeriesCheck
