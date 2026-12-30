import FormulaLanguage

/-! The eighteen native coordinates of the published box and the angle chart
are described by finite sign tests. A common bound works for all coordinates
even though the angle representatives use half-open intervals. -/
noncomputable section
namespace Wedge.Formula
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Tame Wedge.Tenth
open Wedge.Terminal Wedge.Publication
set_option maxHeartbeats 2500000
set_option maxRecDepth 5000

theorem table_test {x : Trials → Parameters} (c : Coords x) (B : ℝ) :
    Test {z | x z ∈ box B} := by
  simp only [box, Set.mem_ofPred_eq, Record.unpack]
  repeat' first
    | apply Test.and
    | apply Test.all; intro i
    | apply Test.le
    | apply Test.lt
    | apply Expr.abs
    | exact c _
    | exact Expr.const _

theorem chart_test {x : Trials → Parameters} (c : Coords x) :
    Test {z | Chart (unpack (x z))} := by
  have h (v : Native) : Chart v ↔ (∀ i, Principal (v.rotor i).wedge) ∧
      Principal v.beam.1 ∧ Principal v.beam.2 :=
    ⟨fun d => ⟨d.wedge, d.ax, d.ay⟩, fun d => ⟨d.1, d.2.1, d.2.2⟩⟩
  simp only [h, Principal, Set.mem_Ioo, Record.unpack]
  repeat' first
    | apply Test.and
    | apply Test.all; intro i
    | apply Test.lt
    | exact c _
    | exact Expr.const _

theorem box_bounded (B : ℝ) : Bornology.IsBounded (box B) := by
  let D := |B| + 200 + 2*Real.pi
  have dpos : 0 ≤ D := by unfold D; positivity
  have bd : 200 + 2*Real.pi ≤ D := by unfold D; linarith [abs_nonneg B]
  have bb : B ≤ D := by unfold D; linarith [le_abs_self B, Real.pi_pos]
  rw [isBounded_iff_forall_norm_le]
  refine ⟨D, ?_⟩
  rintro x ⟨sp,w,p,g,d,h,ax,ay,sx,sy⟩
  rw [pi_norm_le_iff_of_nonneg dpos]
  intro j
  rw [Real.norm_eq_abs]
  have speed (i : Fin 3) : |((unpack x).rotor i).speed| ≤ D := (sp i).trans bb
  have wedge (i : Fin 3) : |((unpack x).rotor i).wedge| ≤ D := by
    rw [abs_of_nonneg (w i).1]
    linarith only [bd, Real.pi_pos, (w i).2]
  have phase (i : Fin 3) : |((unpack x).rotor i).phase| ≤ D := by
    rw [abs_of_nonneg (p i).1]
    linarith only [bd, (p i).2]
  have glass (i : Fin 3) : |((unpack x).rotor i).glass| ≤ D := by
    rw [abs_of_nonneg (zero_le_one.trans (g i).1)]
    linarith only [bd, Real.pi_pos, (g i).2]
  fin_cases j
  · exact speed 0
  · exact speed 1
  · exact speed 2
  · exact wedge 0
  · exact wedge 1
  · exact wedge 2
  · exact phase 0
  · exact phase 1
  · exact phase 2
  · exact glass 0
  · exact glass 1
  · exact glass 2
  · change |x 12| ≤ D
    rw [abs_of_nonneg (by linarith only [d.1] : 0 ≤ x 12)]
    linarith only [bd, Real.pi_pos, d.2]
  · change |x 13| ≤ D
    rw [abs_of_nonneg (by linarith only [h.1] : 0 ≤ x 13)]
    linarith only [bd, Real.pi_pos, h.2]
  · exact ax.trans (by linarith only [bd, Real.pi_pos])
  · exact ay.trans (by linarith only [bd, Real.pi_pos])
  · exact sx.trans (by linarith only [bd, Real.pi_pos])
  · exact sy.trans (by linarith only [bd, Real.pi_pos])

#print axioms table_test
#print axioms chart_test
#print axioms box_bounded
end Wedge.Formula
