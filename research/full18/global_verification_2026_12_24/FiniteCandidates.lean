import RateWindow
import SpecNine

/-! Finiteness of the entire set of compatible native parameter vectors.
No hypothesis about the existence of phase slices or a global inverse is
needed. All competitors must be admissible at the seventeen clock ticks.
Only their first nine pairs of positions need to agree with the input. -/
noncomputable section
namespace Wedge.Candidates
open Wedge.Specialization Wedge.AnalyticOptics Wedge.Witness Wedge.Sampling

theorem generic_finite_candidates (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧
        ∀ x ∈ G, ∀ m : ℕ, 9 ≤ m → Set.Finite (fiber s m x) := by
  obtain ⟨V,op,dense,sub,fin⟩ := finite_nine
  refine ⟨scale (20 / s) ⁻¹' V,op.preimage (scale_continuous _),
    fun x hx => (allowed_iff s x).mpr (sub hx), ?_, ?_⟩
  · intro x hx
    have u := dense ((allowed_iff s x).mp hx)
    have im : scale (s / 20) '' V ⊆ scale (20 / s) ⁻¹' V := by
      rintro _ ⟨z,hz,rfl⟩
      change scale (20 / s) (scale (s / 20) z) ∈ V
      rwa [undo' hs]
    have q : scale (s / 20) (scale (20 / s) x) ∈ closure (scale (s / 20) '' V) :=
      image_closure_subset_closure_image (scale_continuous _) ⟨_,u,rfl⟩
    rw [undo hs] at q
    exact closure_mono im q
  · intro x hx m hm
    have h : Set.Finite {y ∈ refFiber (scale (20 / s) x) | window y} :=
      finite_native (S := refFiber (scale (20 / s) x)) (fin _ hx)
    exact (finite_at_rate hs h).subset (fewer_candidates x hm)

/-- If all relevant readings are part of the data, no separate
continuation assumption about the next eight ticks has to be made. -/
theorem generic_finite_seventeen (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧ ∀ x ∈ G, Set.Finite (fiber s 17 x) := by
  obtain ⟨G,op,sub,dense,h⟩ := generic_finite_candidates s hs
  exact ⟨G,op,sub,dense,fun x hx => h x hx 17 (by decide)⟩

#print axioms generic_finite_candidates
#print axioms generic_finite_seventeen
end Wedge.Candidates

