import TableTwo
import VerifiedSeventeen
import LowerSchedules

/-! Ten fixed exposures for generic global identification. A schedule
is chosen independently of the unknown scanner. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000
open Wedge.Fold Wedge.Fold.Physical Wedge.Arbitrary

def identifies {m : ℕ} (B : ℝ) (τ : Fin m → ℝ) : Prop :=
  ∃ E : Set Parameters, IsMeagre E ∧ ∀ x ∈ box B ∩ domain τ, x ∉ E →
    ∀ y ∈ box B ∩ domain τ, trace τ x = trace τ y → x = y

def tenth (τ : Times) (t : ℝ) (i : Fin 10) : ℝ :=
  if h : i.val < 9 then τ ⟨i.val,h⟩ else t

theorem box_sub (B : ℝ) : box B ⊆ unrestricted := by
  rintro x ⟨_,w,p,g,_⟩
  refine ⟨w,fun i => (g i).1,?_⟩
  intro i hi
  have r : i = 6 ∨ i = 7 ∨ i = 8 := by
    unfold Tenth.phase at hi
    omega
  rcases r with rfl|rfl|rfl
  · exact p 0
  · exact p 1
  · exact p 2

theorem first_part {τ : Times} {t : ℝ} {x : Parameters} (h : x ∈ domain (tenth τ t)) :
    x ∈ domain τ ∧ valid x t := by
  refine ⟨⟨h.chart,fun i => ?_⟩,h.chart,?_⟩
  · have a := h.strict (Fin.castLE (by decide : 9 ≤ 10) i)
    simpa only [tenth,Fin.val_castLE,dif_pos i.isLt,Fin.eta] using a
  · exact h.strict 9

theorem first_trace {τ : Times} {t : ℝ} {x y : Parameters}
    (h : trace (tenth τ t) x = trace (tenth τ t) y) :
    trace τ x = trace τ y ∧ posn x t = posn y t := by
  refine ⟨funext fun i => ?_,congrFun h 9⟩
  have a : posn x (tenth τ t (Fin.castLE (by decide : 9 ≤ 10) i)) =
      posn y (tenth τ t (Fin.castLE (by decide : 9 ≤ 10) i)) :=
    congrFun h (Fin.castLE (by decide : 9 ≤ 10) i)
  simp only [tenth,Fin.val_castLE,dif_pos i.isLt,Fin.eta] at a
  exact a

theorem upper {τ : Times} (h : TenIdentifies τ) :
    ∃ T : Set ℝ, T.Countable ∧ ∀ t ∉ T, ∀ B, identifies B (tenth τ t) := by
  obtain ⟨T,ct,good⟩ := h
  refine ⟨T,ct,?_⟩
  intro t ht B
  obtain ⟨E,thin,g⟩ := good t ht
  refine ⟨E,thin,?_⟩
  rintro x ⟨b,d⟩ ok y ⟨c,r⟩ eq
  obtain ⟨dx,vx⟩ := first_part d
  obtain ⟨dy,vy⟩ := first_part r
  obtain ⟨p,q⟩ := first_trace eq
  exact g x (box_sub B b) ok dx vx y (box_sub B c) dy vy p q

theorem ten_suffice :
    ∃ τ : Fin 10 → ℝ, ∀ B : ℝ, identifies B τ := by
  obtain ⟨T,ct,g⟩ := upper (Verified.uniform_ten (s:=20) (by norm_num))
  have ne : T ≠ Set.univ := by
    intro eq
    rw [eq] at ct
    exact Set.not_countable_univ ct
  obtain ⟨t,ht⟩ := Set.nonempty_compl.mpr ne
  exact ⟨_,g t ht⟩

#print axioms box_sub
#print axioms first_part
#print axioms first_trace
#print axioms upper
#print axioms ten_suffice
end Wedge.Publication
