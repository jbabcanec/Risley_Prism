import TimesTameGraph
import TimesTameFaces

/-! Bound the full scanner ambiguity, including competitors with
a unit index or singular first-nine derivative. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

open Wedge.Publication Wedge.Dimension Wedge.Specialization
variable {B : ℝ} {I : Set ℝ} {t : ℝ}

def scanSet (B : ℝ) (τ : Times) (t : ℝ) := box B ∩ domain (tenth τ t)

def ambiguousTen (B : ℝ) (τ : Times) (t : ℝ) : Set Parameters :=
  {x ∈ scanSet B τ t | ∃ y ∈ scanSet B τ t, x ≠ y ∧
    trace (tenth τ t) x = trace (tenth τ t) y}

def duplicateTen (B : ℝ) (τ : Times) (t : ℝ) : Set (Fin 10 → Plane) :=
  {z | ∃ x ∈ scanSet B τ t, ∃ y ∈ scanSet B τ t, x ≠ y ∧
    trace (tenth τ t) x = z ∧ trace (tenth τ t) y = z}

theorem ambiguity_bound (w : RankWitness τ) (good : t ∉ failures (box B) τ) :
    dimH (ambiguousTen B τ t) ≤ 17 := by
  let F := flattened τ
  let D := singular τ ∪ (domain τ ∩ faces B)
  let G := regular F (openNine τ)
  have small : dimH D ≤ 17 := by
    unfold D
    rw [dimH_union]
    exact max_le (singular_dimension w) ((dimH_mono inter_subset_right).trans (faces_dimension B))
  have image : dimH (F '' D) ≤ 17 := by
    apply le_trans (analytic_image ?_) small
    rintro x (h|h)
    · exact flatAnalytic τ x h.1.1
    · exact flatAnalytic τ x h.1
  have back : dimH (G ∩ F ⁻¹' (F '' D)) ≤ 17 :=
    regular_pullback (fun x hx => flatAnalytic τ x hx.1.1) (fun _ hx => hx.2) image
  have project : dimH (Prod.fst '' regularPairs B τ t) ≤ 17 :=
    (analytic_image (fun _ _ => (ContinuousLinearMap.fst ℝ Parameters Parameters).analyticAt _)).trans
      (regular_dimension good)
  have ordinary (x : Parameters) (h : x ∈ scanSet B τ t) (nd : x ∉ D) :
      x ∈ interior (box B) ∧ x ∈ G := by
    have dom := (first_part h.2).1
    obtain ⟨a,idx⟩ := off_faces h.1 fun k => nd (Or.inr ⟨dom,k⟩)
    exact ⟨a,⟨dom,idx⟩,(flat_regular dom).mpr (Classical.byContradiction
      fun n => nd (Or.inl ⟨⟨dom,idx⟩,n⟩))⟩
  apply le_trans (dimH_mono (t := D ∪ (G ∩ F ⁻¹' (F '' D)) ∪
    (Prod.fst '' regularPairs B τ t)) ?_)
  · rw [dimH_union,dimH_union]
    exact max_le (max_le small back) project
  rintro x ⟨hx,y,hy,ne,eq⟩
  by_cases xd : x ∈ D
  · exact Or.inl (Or.inl xd)
  obtain ⟨a,r⟩ := ordinary x hx xd
  by_cases yd : y ∈ D
  · exact Or.inl (Or.inr ⟨r,y,yd,congrArg coord (first_trace eq).1.symm⟩)
  obtain ⟨b,s⟩ := ordinary y hy yd
  exact Or.inr ⟨(x,y),⟨⟨⟨a,hx.2⟩,b,hy.2⟩,ne,eq,s.2⟩,rfl⟩

theorem duplicate_bound (w : RankWitness τ) (good : t ∉ failures (box B) τ) :
    dimH (duplicateTen B τ t) ≤ 17 := by
  apply le_trans (dimH_mono ?_) ((record_image (τ := tenth τ t)
    (S := ambiguousTen B τ t) (fun _ h => h.1.2)).trans (ambiguity_bound w good))
  rintro z ⟨x,hx,y,hy,ne,ex,ey⟩
  exact ⟨x,⟨hx,y,hy,ne,ex.trans ey.symm⟩,ex⟩

#print axioms ambiguity_bound
#print axioms duplicate_bound
end Wedge.Tame
