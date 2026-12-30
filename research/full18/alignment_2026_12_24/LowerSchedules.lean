import PhysicalFoldOne
import ArbitraryUnbounded
import Mathlib.Data.Set.Card

/-! No restriction on repeats or signs of timestamps is needed for the
open set of ambiguous input scanners. -/
noncomputable section
open Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1800000

variable {m : ℕ} {B t : ℝ}

def OpenAmbiguity (time : Fin m → ℝ) (B : ℝ) : Prop :=
  ∃ V : Set Parameters, IsOpen V ∧ V.Nonempty ∧
    ∀ x ∈ V, x ∈ prior B ∩ domain time ∧
      ∃ y ∈ prior B ∩ domain time, x ≠ y ∧ Record.trace time x = Record.trace time y

theorem under_projection {τ : Fin 9 → ℝ} {time : Fin m → ℝ}
    (h : RegularMultiple τ (prior B)) (sub : range time ⊆ range τ) :
    OpenAmbiguity time B := by
  obtain ⟨V,hV,⟨z,hz⟩,pairs⟩ := h
  obtain ⟨x,hx,_,_,_,ex,_⟩ := pairs z hz
  have o := (finiteChart τ).2.continuousOn.isOpen_inter_preimage (finiteChart τ).1 hV
  refine ⟨prior B ∩ (domain τ ∩ Record.trace τ ⁻¹' V), (prior_open B).inter o,
    ⟨x,hx.1,hx.2,show Record.trace τ x ∈ V from ex.symm ▸ hz⟩,?_⟩
  have res {u : Parameters} (hu : u ∈ domain τ) : u ∈ domain time := by
    refine ⟨hu.1,?_⟩
    intro k
    obtain ⟨i,hi⟩ := sub (mem_range_self k)
    rw [← hi]
    exact hu.2 i
  intro p hp
  obtain ⟨a,ha,b,hb,ab,ea,eb,_⟩ := pairs (Record.trace τ p) hp.2.2
  have r : ∃ y ∈ prior B ∩ domain τ, p ≠ y ∧ Record.trace τ p = Record.trace τ y := by
    by_cases e : p = a
    · exact ⟨b,hb,e.symm ▸ ab,eb.symm⟩
    · exact ⟨a,ha,e,ea.symm⟩
  obtain ⟨y,hy,ne,same⟩ := r
  refine ⟨⟨hp.1,res hp.2.1⟩,y,⟨hy.1,res hy.2⟩,ne,?_⟩
  funext k
  obtain ⟨i,hi⟩ := sub (mem_range_self k)
  simp only [Record.trace,observations,← hi]
  exact congrFun same i

theorem complete_schedule (time : Fin m → ℝ) (hm : m ≤ 9) :
    ∃ τ : Fin 9 → ℝ, Function.Injective τ ∧ range time ⊆ range τ := by
  have card : (range time).ncard ≤ 9 := by
    have le := Set.ncard_image_le (f := time) (Set.finite_univ (α := Fin m))
    simpa [Set.ncard_univ] using le.trans (show (Set.univ : Set (Fin m)).ncard ≤ 9 by
      simpa [Set.ncard_univ] using hm)
  obtain ⟨S,sub,_,size⟩ := Set.infinite_univ.exists_superset_ncard_eq
    (Set.subset_univ (range time)) (Set.finite_range time) card
  have f : S.Finite := Set.finite_of_ncard_ne_zero (by rw [size]; decide)
  let _ := f.fintype
  have c : Fintype.card S = 9 := by rw [← Nat.card_eq_fintype_card]; exact size
  let e := Fintype.equivFinOfCardEq c
  refine ⟨fun i => (e.symm i).val,fun i j h => e.symm.injective (Subtype.ext h),?_⟩
  intro y hy
  let s : S := ⟨y,sub hy⟩
  exact ⟨e s,congrArg Subtype.val (e.symm_apply_apply s)⟩

theorem at_most_nine (ht : t*t = (disc:ℝ)) (one : OneExpansion t) (hB : 0 < B)
    (time : Fin m → ℝ) (hm : m ≤ 9) : OpenAmbiguity time B := by
  obtain ⟨τ,d,sub⟩ := complete_schedule time hm
  exact under_projection (all_nine ht one hB τ d) sub

open Wedge.Arbitrary Wedge.GlobalReduction

theorem rank_nine (ht : t*t = (disc:ℝ)) (one : OneExpansion t)
    {time : Fin 9 → ℝ} (d : Function.Injective time) : RankWitness time := by
  obtain ⟨V,_,⟨z,hz⟩,pairs⟩ := all_nine ht one zero_lt_one time d
  obtain ⟨x,⟨hx,dx⟩,_,_,_,_,_,reg,_⟩ := pairs z hz
  refine ⟨x,⟨dx,?_⟩,reg⟩
  intro i
  exact lt_trans (by norm_num : (1:ℝ) < 13/10) (hx.2.2.2.2.2.1 i).1

theorem ten_and_lower (proof17 : GenericIdentification)
    (ht : t*t = (disc:ℝ)) (one : OneExpansion t) :
    (∀ time : Fin 9 → ℝ, Function.Injective time → TenIdentifies time) ∧
    (∀ m ≤ 9, ∀ time : Fin m → ℝ, ∀ B > 0, OpenAmbiguity time B) :=
  ⟨fun _ d => unbounded proof17 (rank_nine ht one d),
    fun _ hm time _ hB => at_most_nine ht one hB time hm⟩

#print axioms rank_nine
#print axioms ten_and_lower
#print axioms under_projection
#print axioms complete_schedule
#print axioms at_most_nine
end Wedge.Fold.Physical
