import VerifiedSeventeen

/-! A polynomial zero set in record space gives a relatively closed
exceptional subset of the image. Its full inverse image includes the
unit-index faces of the physical parameter box. -/
noncomputable section
namespace Wedge.Publication
open Set Filter Topology Wedge.Specialization Wedge.Witness Wedge.Graph
open Wedge.Readout Wedge.Identification Wedge.Flow Wedge.Dimension
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 3000000
set_option maxRecDepth 5000

abbrev Record17 := Fin 17 → Plane
abbrev Equation := MvPolynomial (Fin 34) ℂ

def positions (Y : Record17) (i : Fin 34) : ℂ :=
  (component (Y ⟨i.val/2,by omega⟩) (i.val % 2 == 1) : ℝ)

def zeroSet (q : Equation) := {Y : Record17 | atRecord positions q Y = 0}

theorem closed_zero (q : Equation) : IsClosed (zeroSet q) := by
  have c : Continuous (atRecord positions q) := by
    have parts (i : Fin 34) : Continuous (fun Y => positions Y i) := by
      unfold positions component
      by_cases h : (i.val % 2 == 1) = true <;> simp [h] <;> fun_prop
    exact continuous_iff_continuousAt.mpr fun Y =>
      (Specialization.continuous_eval (y:=positions) (U:=Set.univ) (b:=Y)
        (fun i => (parts i).continuousWithinAt) q).continuousAt Filter.univ_mem
  exact isClosed_eq c continuous_const

theorem zero_iff {q : Equation} (s : ℝ) (x : Parameters) :
    trace (clock s 17) x ∈ zeroSet q ↔
    atRecord (Specialization.output scanner) q (Sampling.scale (20/s) x) = 0 := by
  rw [← Sampling.trace_eq]
  rfl

theorem small_preimage {q : Equation} {s : ℝ} (hs : 0 < s)
    (nz : ∃ z ∈ allowed, atRecord (Specialization.output scanner) q z ≠ 0) :
    dimH (admissible s ∩ trace (clock s 17) ⁻¹' zeroSet q) ≤ 17 := by
  let D := {z ∈ allowed | atRecord (Specialization.output scanner) q z = 0}
  have sub : admissible s ∩ trace (clock s 17) ⁻¹' zeroSet q ⊆
      exceptionalPlanes ∪ Sampling.scale (s/20) '' D := by
    rintro x ⟨⟨dx,rx⟩,hit⟩
    by_cases edge : x ∈ exceptionalPlanes
    · exact Or.inl edge
    have idx (i : Fin 3) : 1 < ((unpack x).rotor i).glass :=
      lt_of_le_of_ne (rx.glass i) fun e => edge (Or.inr (mem_iUnion.mpr ⟨i,e.symm⟩))
    exact Or.inr ⟨_,⟨(allowed_iff _ _).mp ⟨dx,idx⟩,(zero_iff s x).mp hit⟩,undo hs x⟩
  apply (dimH_mono sub).trans
  rw [dimH_union]
  exact max_le planes ((scale_image _ _).trans (denominator q nz))

theorem small_restriction {s : ℝ} {S : Set Parameters} {C : Set Record17}
    (sub : S ⊆ admissible s) (small : dimH (admissible s ∩ trace (clock s 17) ⁻¹' C) ≤ 17) :
    dimH ((trace (clock s 17) '' S) ∩ C) ≤ 17 ∧
    dimH (S ∩ trace (clock s 17) ⁻¹' C) ≤ 17 := by
  have z := (dimH_mono (show S ∩ trace (clock s 17) ⁻¹' C ⊆ admissible s ∩ trace (clock s 17) ⁻¹' C from fun _ h => ⟨sub h.1,h.2⟩)).trans small
  refine ⟨?_,z⟩
  rw [← image_inter_preimage]
  exact (record_image (fun _ h => (sub h.1).1)).trans z

#print axioms closed_zero
#print axioms zero_iff
#print axioms small_preimage
#print axioms small_restriction
end Wedge.Publication
