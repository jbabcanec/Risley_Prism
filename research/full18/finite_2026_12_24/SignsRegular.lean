import FormulaReduction

/-! A single exception set suffices for every positive speed bound.
Outside it, every rival has an invertible derivative, including rivals
admitted up to the index boundary. -/

noncomputable section
namespace Wedge.Local
open Set Filter Topology Wedge.Formula Wedge.Tame
open Wedge.Tenth Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 2200000
set_option maxRecDepth 4000

open Wedge.Publication Wedge.Dimension Wedge.Arbitrary Wedge.Fold Wedge.Specialization

def irregularNine (τ : Times) :=
  {x ∈ eligible τ | ¬ Function.Injective (fderiv ℝ (flattened τ) x)}

def meetsIrregular (τ : Times) :=
  eligible τ ∩ (flattened τ) ⁻¹' (flattened τ '' irregularNine τ)

variable {τ : Times}

theorem irregular_dimension (w : RankWitness τ) : dimH (irregularNine τ) ≤ 17 := by
  apply le_trans (dimH_mono (t := singular τ ∪ exceptionalPlanes) ?_)
  · rw [dimH_union]
    exact max_le (singular_dimension w) planes
  rintro x ⟨dx,notreg⟩
  by_cases m : x ∈ exceptionalPlanes
  · exact Or.inr m
  have idx (i : Fin 3) : 1 < ((unpack x).rotor i).glass :=
    lt_of_le_of_ne (dx.2 i) fun e => m (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
  exact Or.inl ⟨⟨dx.1,idx⟩,fun r => notreg ((flat_regular dx.1).mpr r)⟩

theorem meets_dimension (w : RankWitness τ) : dimH (meetsIrregular τ) ≤ 17 := by
  let S := irregularNine τ
  let D := eligible τ \ S
  let F := flattened τ
  have small := irregular_dimension w
  have im : dimH (F '' S) ≤ 17 :=
    (analytic_image (fun x hx => flatAnalytic τ x hx.1.1)).trans small
  have reg : ∀ x ∈ D, Function.Injective (fderiv ℝ F x) :=
    fun _ hx => Classical.byContradiction fun n => hx.2 ⟨hx.1,n⟩
  have back : dimH (D ∩ F ⁻¹' (F '' S)) ≤ 17 :=
    regular_pullback (fun x hx => flatAnalytic τ x hx.1.1) reg im
  apply le_trans (dimH_mono (t := S ∪ (D ∩ F ⁻¹' (F '' S))) ?_)
  · rw [dimH_union]
    exact max_le small back
  rintro x ⟨e,m⟩
  by_cases h : x ∈ S
  · exact Or.inl h
  exact Or.inr ⟨⟨e,h⟩,m⟩

#print axioms irregular_dimension
#print axioms meets_dimension
end Wedge.Local
