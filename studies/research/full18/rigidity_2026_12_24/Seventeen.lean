import WideClock

/-! Conditional transfer to the actual native chart, for every positive
real sampling frequency, with the strict half-rate window. -/
noncomputable section
namespace Wedge.Flow
open Wedge.Specialization Wedge.Witness Wedge.Cover Wedge.Graph
open Wedge.Readout Wedge.Identification
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 1800000
set_option maxRecDepth 4000

/-- The generator is chosen on the generic locus. Alternatives may
lie on chart boundaries such as a zero wedge or unit index,
subject to strict transmission at the measured times. -/
theorem seventeen (solve : Alignment) {s : ℝ} (hs : 0 < s) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let G := {x ∈ allowedAt s |
        atRecord (Specialization.output scanner) q (Sampling.scale (20/s) x) ≠ 0}
      IsOpen G ∧ allowedAt s ⊆ closure G ∧
      ∀ x ∈ G, Range s x → (∀ i, 0 < ((unpack x).rotor i).wedge) →
        ∀ y ∈ domain (clock s 17), Range s y →
        trace (clock s 17) x = trace (clock s 17) y → x = y := by
  obtain ⟨q,op,den,identify⟩ := wide_reference solve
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

#print axioms seventeen
end Wedge.Flow
