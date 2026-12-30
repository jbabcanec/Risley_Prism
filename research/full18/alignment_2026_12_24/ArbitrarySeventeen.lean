import ArbitraryCarriers
import ArbitraryImages

/-! Hausdorff dimension of ambiguous parameters and records, for every
positive sampling rate. The upper bound includes flat and unit-index
generators as well as such alternatives. -/
noncomputable section
namespace Wedge.Dimension
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Witness Wedge.Specialization Wedge.Tenth Wedge.Flow Wedge.Sampling
set_option maxHeartbeats 2300000
set_option maxRecDepth 4000

def admissible (s : ℝ) := {x ∈ domain (clock s 17) | Flow.Range s x}
def ambiguous (s : ℝ) := {x ∈ admissible s | ∃ y ∈ admissible s,
  x ≠ y ∧ trace (clock s 17) x = trace (clock s 17) y}

theorem ambiguous_dimension (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    dimH (ambiguous s) ≤ 17 := by
  obtain ⟨q,_,dense,identify⟩ := seventeen solve hs
  let D := {z ∈ allowed | atRecord (Specialization.output scanner) q z = 0}
  have small : dimH D ≤ 17 := by
    apply denominator
    obtain ⟨t,h⟩ := center_inside.exists
    have ht : Sampling.scale (s/20) (center t) ∈ allowedAt s := by
      rw [allowed_iff,undo' hs]
      exact h
    obtain ⟨x,hx,ne⟩ := Set.Nonempty.of_closure ⟨_,dense ht⟩
    exact ⟨_,(allowed_iff _ _).mp hx,ne⟩
  have sub : ambiguous s ⊆ exceptionalPlanes ∪ Sampling.scale (s/20) '' D := by
    rintro x ⟨⟨dx,rx⟩,y,⟨dy,ry⟩,diff,same⟩
    by_cases edge : x ∈ exceptionalPlanes
    · exact Or.inl edge
    have index (i : Fin 3) : 1 < ((unpack x).rotor i).glass :=
      lt_of_le_of_ne (rx.glass i) fun e => edge (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
    have pos (i : Fin 3) : 0 < ((unpack x).rotor i).wedge :=
      lt_of_le_of_ne (rx.tilt i).1 fun e => edge (Or.inl (mem_iUnion.mpr ⟨i,e.symm⟩))
    have hx : x ∈ allowedAt s := ⟨dx,index⟩
    right
    refine ⟨Sampling.scale (20/s) x,⟨(allowed_iff _ _).mp hx,?_⟩,undo hs x⟩
    by_contra nz
    exact diff (identify x ⟨hx,nz⟩ rx pos y dy ry same)
  apply (dimH_mono sub).trans
  rw [dimH_union]
  exact max_le planes ((scale_image _ _).trans small)

theorem ambiguous_records (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' ambiguous s) ≤ 17 :=
  (record_image (fun _ h => h.1.1)).trans (ambiguous_dimension solve hs)

theorem full_records {s : ℝ} (hs : 0 < s) {S : Set Parameters}
    (sub : S ⊆ allowedAt s) (ne : (interior S).Nonempty) :
    dimH (trace (clock s 17) '' S) = 18 := by
  let f := Sampling.scale (20/s)
  let g := Sampling.scale (s/20)
  have a : f '' S ⊆ allowed := by
    rintro _ ⟨x,hx,rfl⟩
    exact (allowed_iff _ _).mp (sub hx)
  have b : (interior (f '' S)).Nonempty := by
    obtain ⟨x,hx⟩ := ne
    have t : g ⁻¹' interior S ⊆ f '' S := fun z hz => ⟨g z,interior_subset hz,undo' hs z⟩
    refine ⟨f x,interior_maximal t (isOpen_interior.preimage (scale_continuous _)) ?_⟩
    change Sampling.scale (s/20) (Sampling.scale (20/s) x) ∈ interior S
    rwa [undo hs]
  have eq : trace (clock20 17) '' (f '' S) = trace (clock s 17) '' S := by
    rw [image_image]
    simp only [f,Sampling.trace_eq]
  rw [← eq]
  exact reference_records a b

#print axioms ambiguous_dimension
#print axioms ambiguous_records
#print axioms full_records
end Wedge.Dimension
