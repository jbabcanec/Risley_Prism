import TenthNative
import RealReadout

/-! Move a rational grid's time origin. Each choice of the three
integer turns gives a homeomorphism of the signed 18-coordinate chart.
The prior itself is normalized back to a single turn per phase. -/
noncomputable section
open Set TopologicalSpace
namespace Wedge.Tenth
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Readout.RealClock
set_option maxHeartbeats 1400000

def phase (i : Fin 18) := 6 ≤ i.val ∧ i.val < 9
instance (i : Fin 18) : Decidable (phase i) := by unfold phase; infer_instance

def translate (r : ℝ) (z : Fin 18 → ℤ) (x : Parameters) : Parameters :=
  fun i => if phase i then x i + 2 * Real.pi * x (i-6) * r - (z i : ℝ) * (2 * Real.pi)
           else x i

theorem translate_cont (r : ℝ) (z : Fin 18 → ℤ) : Continuous (translate r z) := by
  apply continuous_pi
  intro i
  by_cases h : phase i
  · simp only [translate,if_pos h]
    exact ((continuous_apply i).add
      ((continuous_const.mul (continuous_apply (i-6))).mul continuous_const)).sub continuous_const
  · simp only [translate,if_neg h]
    exact continuous_apply i

theorem translate_back (r : ℝ) (z : Fin 18 → ℤ) (x : Parameters) :
    translate (-r) (-z) (translate r z x) = x := by
  funext i
  by_cases h : phase i
  · have h' : ¬ phase (i-6) :=
      (by decide : ∀ j : Fin 18, phase j → ¬ phase (j-6)) i h
    simp only [translate,if_pos h,if_neg h',Pi.neg_apply,Int.cast_neg]
    ring
  · simp only [translate,if_neg h]

def rebase (r : ℝ) (z : Fin 18 → ℤ) : Parameters ≃ₜ Parameters where
  toFun := translate r z
  invFun := translate (-r) (-z)
  continuous_toFun := translate_cont r z
  continuous_invFun := translate_cont (-r) (-z)
  left_inv := translate_back r z
  right_inv x := by simpa only [neg_neg] using translate_back (-r) (-z) x

theorem rebaseSmall (r : ℝ) (z : Fin 18 → ℤ) {A : Set Parameters} (h : IsMeagre A) :
    IsMeagre (translate r z ⁻¹' A) := by
  let e := rebase r z
  obtain ⟨U,sub,g,d⟩ := mem_residual.mp h
  exact mem_residual.mpr ⟨e ⁻¹' U,fun _ p => sub p,g.preimage e.continuous,
    d.preimage e.isOpenMap⟩

def fullPhases (x : Parameters) := ∀ i, phase i → full (x i)

def independentPhases (P : Set Parameters) : Prop :=
  (∀ x ∈ P, fullPhases x) ∧
  ∀ x ∈ P, ∀ y, fullPhases y → (∀ i, ¬ phase i → y i = x i) → y ∈ P

theorem normalize {P : Set Parameters} (prior : independentPhases P)
    {x : Parameters} (hx : x ∈ P) (r : ℝ) :
    ∃ z, translate r z x ∈ P := by
  let u (i : Fin 18) := x i + 2 * Real.pi * x (i-6) * r
  have pos : 0 < 2 * Real.pi := by positivity
  have ex (i : Fin 18) : ∃ k : ℤ, full (u i - (k : ℝ) * (2 * Real.pi)) := by
    obtain ⟨m,h,_⟩ := existsUnique_sub_zsmul_mem_Ico pos (u i) 0
    refine ⟨m,?_⟩
    simpa only [zsmul_eq_mul, zero_add,mem_Ico,full] using h
  choose z hz using ex
  refine ⟨z,prior.2 x hx _ ?_ ?_⟩
  · intro i h
    simpa only [translate,if_pos h,u] using hz i
  · intro i h
    simp only [translate,if_neg h]

theorem distinguish {x y : Parameters} (hx : fullPhases x) (hy : fullPhases y)
    {r : ℝ} {z w : Fin 18 → ℤ} (e : translate r z x = translate r w y) :
    x = y := by
  have fixed (i : Fin 18) (h : ¬ phase i) : x i = y i := by
    simpa only [translate, if_neg h] using congrFun e i
  funext i
  by_cases h : phase i
  · have h' : ¬ phase (i-6) :=
      (by decide : ∀ j : Fin 18, phase j → ¬ phase (j-6)) i h
    have u := congrFun e i
    simp only [translate,if_pos h,fixed _ h'] at u
    have rel : x i = y i + (↑(z i - w i) : ℝ) * (2*Real.pi) := by
      rw [Int.cast_sub]
      linarith only [u]
    apply fullInjective (hx i h) (hy i h)
    rw [rel]
    simp only [circle,Real.cos_add_int_mul_two_pi,Real.sin_add_int_mul_two_pi]
  · exact fixed i h

#print axioms translate_cont
#print axioms translate_back
#print axioms rebaseSmall
#print axioms normalize
#print axioms distinguish
end Wedge.Tenth
