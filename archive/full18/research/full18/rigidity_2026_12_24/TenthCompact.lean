import TenthBaire

/-! Closed equalities on locally closed domains have sigma-compact
images under continuous maps in second countable, locally compact spaces. -/
noncomputable section
open Set TopologicalSpace
namespace Wedge.Tenth

theorem compactIncidence {X Y Z : Type} [TopologicalSpace X] [TopologicalSpace Y]
    [TopologicalSpace Z] [SecondCountableTopology X] [LocallyCompactSpace X]
    [T2Space Y] (D : Set X) (d : IsLocallyClosed D)
    (f g : X → Y) (hf : ∀ x ∈ D, ContinuousAt f x)
    (hg : ∀ x ∈ D, ContinuousAt g x) (p : X → Z) (hp : Continuous p) :
    IsSigmaCompact {z | ∃ x ∈ D, f x = g x ∧ p x = z} := by
  have : LocallyCompactSpace D := d.locallyCompactSpace
  have f' : Continuous (fun x : D => f x.val) :=
    (show ContinuousOn f D from fun x hx => (hf x hx).continuousWithinAt).domRestrict
  have g' : Continuous (fun x : D => g x.val) :=
    (show ContinuousOn g D from fun x hx => (hg x hx).continuousWithinAt).domRestrict
  have k : IsSigmaCompact {x : D | f x.val = g x.val} :=
    isSigmaCompact_iff_sigmaCompactSpace.mpr (isClosed_eq f' g').sigmaCompactSpace
  have e : {z | ∃ x ∈ D, f x = g x ∧ p x = z} =
      (fun x : D => p x.val) '' {x : D | f x.val = g x.val} := by
    ext z
    constructor
    · rintro ⟨x,hx,h,px⟩
      exact ⟨⟨x,hx⟩,h,px⟩
    · rintro ⟨x,h,px⟩
      exact ⟨x.val,x.property,h,px⟩
  rw [e]
  exact k.image (hp.comp continuous_subtype_val)

#print axioms compactIncidence
end Wedge.Tenth
