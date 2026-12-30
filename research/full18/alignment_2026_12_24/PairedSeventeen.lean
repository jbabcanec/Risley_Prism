import PairedDescent
import ArbitraryRecordDimension

/-! Native consequences of the common-field comparison. The rate
transfer follows Seventeen. The dimension estimate uses the same
denominator and boundary carriers as ArbitrarySeventeen. -/
noncomputable section
namespace Wedge.Paired
open Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 2300000
set_option maxRecDepth 4500

theorem seventeen (solve : Comparison) {s : ℝ} (hs : 0 < s) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let G := {x ∈ allowedAt s |
        atRecord (Specialization.output scanner) q (Sampling.scale (20/s) x) ≠ 0}
      IsOpen G ∧ allowedAt s ⊆ closure G ∧
      ∀ x ∈ G, Range s x → (∀ i, 0 < ((unpack x).rotor i).wedge) →
        ∀ y ∈ domain (clock s 17), Range s y →
        trace (clock s 17) x = trace (clock s 17) y → x = y := by
  obtain ⟨q,op,den,identify⟩ := Paired.wide_reference solve
  let V := {x ∈ allowed | atRecord (Specialization.output scanner) q x ≠ 0}
  let f := Sampling.scale (20/s)
  let g := Sampling.scale (s/20)
  have eq : {x ∈ allowedAt s | atRecord (Specialization.output scanner) q (f x) ≠ 0} =
      f ⁻¹' V := by
    ext x
    simp only [V,Set.mem_preimage,Set.mem_ofPred_eq,allowed_iff,f]
  refine ⟨q,?_,?_,?_⟩
  · rw [eq]
    exact op.preimage (scale_continuous _)
  · rw [eq]
    intro x hx
    have u := den ((allowed_iff s x).mp hx)
    have im : g '' V ⊆ f ⁻¹' V := by
      rintro _ ⟨z,hz,rfl⟩
      change f (g z) ∈ V
      rwa [show f (g z) = z from undo' hs z]
    have h : g (f x) ∈ closure (g '' V) :=
      image_closure_subset_closure_image (scale_continuous _) ⟨_,u,rfl⟩
    rw [show g (f x) = x from undo hs x] at h
    exact closure_mono im h
  · intro x hx rx positive y dy ry same
    have hV : f x ∈ V := ⟨(allowed_iff s x).mp hx.1,hx.2⟩
    obtain ⟨_,v⟩ := wide_admission hs hx.1.1 rx
    obtain ⟨idx,a⟩ := wide_admission hs dy ry
    have phys : Physical wide (scanner.native (f x)) (scanner.beam (f x)) := by
      refine ⟨?_,v.ray,v.x,v.y,v.tangent⟩
      intro i
      refine ⟨v.speed i,v.wedge i,v.phase i,v.positive i,positiveFace _ ?_ (v.wedge i)⟩
      rw [show (scanner.native (f x)).rotor i = (unpack (f x)).rotor i from rfl]
      exact (wedgeScale s x i).symm ▸ positive i
    apply (Function.LeftInverse.injective (undo hs))
    refine identify _ hV _ ((domain_eq s y 17).mpr dy) idx phys a ?_
    rw [Sampling.trace_eq,Sampling.trace_eq]
    exact same

open Set Wedge.Dimension

theorem ambiguous_dimension (solve : Comparison) {s : ℝ} (hs : 0 < s) :
    dimH (ambiguous s) ≤ 17 := by
  obtain ⟨q,_,dense,identify⟩ := Paired.seventeen solve hs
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

theorem ambiguous_records (solve : Comparison) {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' ambiguous s) ≤ 17 :=
  (record_image (fun _ h => h.1.1)).trans (Paired.ambiguous_dimension solve hs)

theorem duplicate_dimension (solve : Comparison) {s : ℝ} (hs : 0 < s) :
    dimH (duplicate s) ≤ 17 := by
  apply le_trans (dimH_mono ?_) (Paired.ambiguous_records solve hs)
  rintro z ⟨x,hx,y,hy,ne,ex,ey⟩
  exact ⟨x,⟨hx,y,hy,ne,ex.trans ey.symm⟩,ex⟩

theorem dimension_gap (solve : Comparison) {s : ℝ} (hs : 0 < s) :
    dimH (trace (clock s 17) '' admissible s) = 18 ∧
    dimH (duplicate s) ≤ 17 ∧ dimH (ambiguous s) ≤ 17 :=
  ⟨record_dimension hs,Paired.duplicate_dimension solve hs,Paired.ambiguous_dimension solve hs⟩


#print axioms seventeen
#print axioms ambiguous_dimension
#print axioms ambiguous_records
#print axioms duplicate_dimension
#print axioms dimension_gap
end Wedge.Paired
