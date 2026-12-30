import CountableTimes
import FoldReduction
import NineExperiment

/-! The lower obstruction and the upper bound use the same topology on
the 18 native coordinates. An open set of ambiguous records gives an
open set of ambiguous scanners when the prior has dense interior.
This step does not use regularity of either inverse branch. -/
noncomputable section
namespace Wedge.Design
open Set TopologicalSpace Filter Topology
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Flow Wedge.Fold
set_option maxHeartbeats 2200000

def Normalization (P : Set Parameters) (τ : Fin 9 → ℝ) : Prop :=
  ∃ (F : Full → Coord) (A : Full → Prop) (t : ℝ) (x : Coord) (D : Full →L[ℝ] Coord),
    t*t = (disc:ℝ) ∧
    (∀ᶠ y in 𝓝 ((0:Scales),x), A y) ∧
    HasStrictFDerivAt F D (0,x) ∧
    (∀ v : Coord, D (0,v) = direction t v) ∧
    RawTaylor F (0,x) t ∧
    ∀ᶠ p : Scales in 𝓝 0, 0 < p.1 → 0 < p.2 → Encoding τ P F A p

theorem open_records {P : Set Parameters} {τ : Fin 9 → ℝ}
    (distinct : Function.Injective τ) (family : Normalization P τ) : Multiple τ P := by
  obtain ⟨_,_,_,_,_,r,h,d,j,v,f⟩ := family
  exact reduction distinct r h d j v f

/-- Both branches can be singular. Continuity alone suffices to
pull back the open record patch to a nonempty open scanner patch. -/
theorem open_scanners {P : Set Parameters} {τ : Fin 9 → ℝ}
    (regularPrior : P ⊆ closure (interior P)) (multiple : Multiple τ P) :
    (interior {x | (rivals P τ x).Nonempty}).Nonempty := by
  obtain ⟨V,op,⟨z,hz⟩,ok⟩ := multiple
  obtain ⟨x,⟨hx,dx⟩,_,_,_,ex,_⟩ := ok z hz
  have n : trace τ ⁻¹' V ∈ 𝓝 x :=
    ((finiteChart τ).2 x dx).continuousAt.preimage_mem_nhds
      (op.mem_nhds (show trace τ x ∈ V from ex.symm ▸ hz))
  have localX : x ∈ interior (domain τ ∩ trace τ ⁻¹' V) :=
    mem_interior_iff_mem_nhds.mpr (inter_mem ((finiteChart τ).1.mem_nhds dx) n)
  obtain ⟨x',inD,inP⟩ := mem_closure_iff.mp (regularPrior hx)
    _ isOpen_interior localX
  refine ⟨x',interior_maximal ?_ (isOpen_interior.inter isOpen_interior) ⟨inD,inP⟩⟩
  rintro a ⟨da,pa⟩
  obtain ⟨d,h⟩ := interior_subset da
  have ha : a ∈ P := interior_subset pa
  obtain ⟨b,⟨pb,db⟩,c,⟨pc,dc⟩,ne,eb,ec⟩ := ok (trace τ a) h
  by_cases same : a = b
  · exact ⟨c,ha,pc,same.symm ▸ ne,d,dc,ec.symm⟩
  · exact ⟨b,ha,pb,same,d,db,eb.symm⟩

theorem nine_insufficient {P : Set Parameters} {τ : Fin 9 → ℝ}
    (regularPrior : P ⊆ closure (interior P)) (distinct : Function.Injective τ)
    (family : Normalization P τ) :
    ¬ IsMeagre {x | (rivals P τ x).Nonempty} := by
  intro small
  exact (open_scanners regularPrior (open_records distinct family)).ne_empty (no_open small)

/-- The initial nine can be arbitrary here. The proof still requires
generic countability for that schedule and a tameness result for the
exceptional times. P may impose additional hardware restrictions. -/
theorem bounded_ten (align : Alignment) {P : Set Parameters}
    (localP : IsLocallyClosed P) {m : ℕ} (sub : P ⊆ bounded m) (τ : Fin 9 → ℝ)
    (nine : IsMeagre {x | ¬ (rivals P τ x).Countable})
    (I : Set ℝ) (tame : (I ∩ failures P τ).Infinite →
      (interior (I ∩ failures P τ)).Nonempty) :
    ∃ T : Set ℝ, T.Finite ∧ T ⊆ I ∧ ∀ t ∈ I, t ∉ T →
      ∃ E : Set Parameters, IsMeagre E ∧
        ∀ x ∈ P, x ∉ E → x ∈ domain τ → valid x t →
        ∀ y ∈ P, y ∈ domain τ → valid y t →
        trace τ x = trace τ y → posn x t = posn y t → x = y :=
  finiteDesign (from_axis_problem align) localP sub (bounded_phases m) τ nine
    (6*(m:ℝ)) (gridGuide (bounded_rates m)) I tame

#print axioms open_records
#print axioms open_scanners
#print axioms nine_insufficient
#print axioms bounded_ten
end Wedge.Design
