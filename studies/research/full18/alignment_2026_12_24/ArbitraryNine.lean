import ArbitraryRank
import ArbitraryFibers
import TenthDesign

/-! Generic records have countably many realizations on the entire
strict chart. Only the true scanner is restricted to indices above one.
Competitors need only transmit at the listed times. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Fold Wedge.Specialization Wedge.Tenth
set_option maxHeartbeats 1900000
variable {τ : Fin 9 → ℝ} {P : Set Parameters}

theorem local_nine (w : RankWitness τ) :
    ∃ G : Set Parameters, IsOpen G ∧ G ⊆ openNine τ ∧ openNine τ ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Parameters, IsOpen U ∧ x ∈ U ∧
        U ⊆ domain τ ∧ InjOn (trace τ) U := by
  obtain ⟨op,dense⟩ := regular_nine w
  refine ⟨_,op,fun _ h => h.1,dense,?_⟩
  intro x hx
  obtain ⟨U,o,m,s,i⟩ := local_inverse (flatAnalytic τ x hx.1.1) hx.2
    ((finiteChart τ).1.mem_nhds hx.1.1)
  exact ⟨U,o,m,s,fun _ a _ b e => i a b (congrArg coord e)⟩

theorem countable_nine (w : RankWitness τ) :
    IsMeagre {x ∈ openNine τ | ¬ {y ∈ domain τ | trace τ y = trace τ x}.Countable} := by
  let F := flattened τ
  let D := domain τ
  let G := regular F (openNine τ)
  obtain ⟨op,dense⟩ := regular_nine w
  have off : IsMeagre (G ∩ F ⁻¹' criticalRecords F D) :=
    thin_regular_preimage (fun z hz => flatAnalytic τ z hz.1.1) op (fun _ hz => hz.2)
      (critical_cover (flatAnalytic τ) (finiteChart τ).1)
      (critical_empty (flatAnalytic τ) (finiteChart τ).1)
  apply ((edge op).union off).mono
  rintro x ⟨hx,big⟩
  by_cases gx : x ∈ G
  · right
    refine ⟨gx,Classical.byContradiction ?_⟩
    intro clean
    have r (y : Parameters) (dy : y ∈ D) (eq : F y = F x) :
        Function.Injective (fderiv ℝ F y) :=
      Classical.byContradiction fun bad => clean ⟨y,⟨dy,bad⟩,eq⟩
    apply big
    apply (countable_fiber (flatAnalytic τ) (finiteChart τ).1 (F x) r).mono
    rintro y ⟨dy,eq⟩
    exact ⟨dy,congrArg coord eq⟩
  exact Or.inl ⟨dense hx,gx⟩

theorem countable_rivals (w : RankWitness τ) (idx : ∀ x ∈ P, indicesAtLeastOne x) :
    IsMeagre {x | ¬ (rivals P τ x).Countable} := by
  apply (thinPlanes.union (countable_nine w)).mono
  intro x large
  by_cases exc : x ∈ exceptionalPlanes
  · exact Or.inl exc
  right
  have h : (rivals P τ x).Nonempty := by
    apply nonempty_iff_ne_empty.mpr
    intro e
    apply large
    rw [e]
    exact countable_empty
  obtain ⟨z,hx,_,_,dx,_⟩ := h
  have ng (i : Fin 3) : 1 < ((unpack x).rotor i).glass := by
    apply lt_of_le_of_ne (idx x hx i)
    intro e
    exact exc (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
  refine ⟨⟨dx,ng⟩,fun ct => large (ct.mono ?_)⟩
  rintro y ⟨_,_,_,_,dy,e⟩
  exact ⟨dy,e.symm⟩

#print axioms local_nine
#print axioms countable_nine
#print axioms countable_rivals
end Wedge.Arbitrary
