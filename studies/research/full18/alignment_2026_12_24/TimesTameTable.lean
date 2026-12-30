import TimesTameAtlas
import TenUpper

/-! The finite parametrization criterion for the published prior. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}

theorem box_locallyClosed (B : ℝ) : IsLocallyClosed (box B) := by
  let C : Set Parameters := {x |
    (∀ i, |((unpack x).rotor i).speed| ≤ B) ∧
    (∀ i, 0 ≤ ((unpack x).rotor i).wedge ∧ ((unpack x).rotor i).wedge ≤ Real.pi/10) ∧
    (∀ i, 0 ≤ ((unpack x).rotor i).phase) ∧
    (∀ i, 1 ≤ ((unpack x).rotor i).glass ∧ ((unpack x).rotor i).glass ≤ 9/5) ∧
    (20 ≤ x 12 ∧ x 12 ≤ 200) ∧ (1/2 ≤ x 13 ∧ x 13 ≤ 15) ∧
    |x 14| ≤ 5*Real.pi/36 ∧ |x 15| ≤ 5*Real.pi/36 ∧ |x 16| ≤ 5 ∧ |x 17| ≤ 5}
  let U : Set Parameters := {x | ∀ i, ((unpack x).rotor i).phase < 2*Real.pi}
  have closed : IsClosed C := by
    unfold C Record.unpack
    simp only [Set.ofPred_and,Set.ofPred_forall]
    repeat' first
      | apply IsClosed.inter
      | apply isClosed_iInter; intro i
      | exact isClosed_le (by fun_prop) (by fun_prop)
  have op : IsOpen U := by
    unfold U Record.unpack
    simp only [Set.ofPred_forall]
    apply isOpen_iInter_of_finite
    intro i
    exact isOpen_lt (by fun_prop) (by fun_prop)
  have eq : box B = C ∩ U := by
    ext x
    constructor
    · rintro ⟨s,w,p,g⟩
      exact ⟨⟨s,w,fun i => (p i).1,g⟩,fun i => (p i).2⟩
    rintro ⟨⟨s,w,p,g⟩,u⟩
    exact ⟨s,w,fun i => ⟨p i,u i⟩,g⟩
  rw [eq]
  exact closed.isLocallyClosed.inter op.isLocallyClosed

theorem table_finite (w : RankWitness τ)
    (charts : Parametrized (incidence (box B) τ I)) :
    (I ∩ failures (box B) τ).Finite :=
  finite_parametrized Tangent.identification w (box_locallyClosed B) (box_sub B) charts

theorem table_identifies (good : t ∉ failures (box B) τ) :
    identifies B (tenth τ t) := by
  rw [failures_eq (box_locallyClosed B)] at good
  refine ⟨_,Classical.byContradiction good,?_⟩
  rintro x ⟨bx,dx⟩ ok y ⟨by',dy⟩ eq
  obtain ⟨a,b⟩ := first_part dx
  obtain ⟨c,d⟩ := first_part dy
  obtain ⟨p,q⟩ := first_trace eq
  by_contra ne
  exact ok ⟨y,⟨bx,by',ne,a,c,p⟩,b,d,q⟩

theorem table_design (w : RankWitness τ)
    (charts : Parametrized (incidence (box B) τ I)) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T → identifies B (tenth τ t) :=
  ⟨_,table_finite w charts,inter_subset_left,fun _ m h =>
    table_identifies fun bad => h ⟨m,bad⟩⟩

#print axioms box_locallyClosed
#print axioms table_finite
#print axioms table_identifies
#print axioms table_design
end Wedge.Tame
