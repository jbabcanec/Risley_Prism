import SpecTransfer
import Identification
import Descent

/-!
Combining optical descent with specialization. The extension G / F in
the optical theorem need only map to the ambient field K. No finite degree
assumption is made on the latter. K may be the field constructed by
faithful_exists.
-/
noncomputable section
namespace Wedge.Specialization
open Wedge.Identification Wedge.Readout Wedge.OpticalDescent
open Filter Topology MvPolynomial

deriving instance Fintype for Wedge.Identification.Coordinate

variable {E K : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Field K] [Algebra ℂ K] {U : Set E}

def output (S : ScannerMap E) (x : E) (i : Fin 34) : ℂ :=
  (component (S.record x ⟨i.val/2,by omega⟩) (i.val % 2 == 1) : ℝ)
def invariant (C : Chart ℝ) (S : ScannerMap E) (x : E) (j : Coordinate) : ℂ :=
  read C S x j

theorem specialize_optics (op : IsOpen U) (conn : IsPreconnected U)
    {ψ : (U → ℂ) →ₐ[ℂ] K} (faith : Faithful ψ)
    (S : ScannerMap E) (C : Chart ℝ)
    (hy : ∀ i, AnalyticOnNhd ℝ (fun x => output S x i) U)
    (hr : ∀ j, AnalyticOnNhd ℝ (fun x => invariant C S x j) U)
    (descended : ∀ j, image ψ (invariant C S) j ∈ observed ψ (output S)) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ U | atRecord (output S) q x ≠ 0}
      IsOpen V ∧ U ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ closure U,
        (∀ i, ContinuousWithinAt (fun x => output S x i) U b) →
        (∀ j, ContinuousWithinAt (fun x => invariant C S x j) U b) →
        Physical C (S.native a) (S.beam a) → Admitted C (S.native b) (S.beam b) →
        S.record a = S.record b → S.native a = S.native b ∧ S.beam a = S.beam b := by
  obtain ⟨p,q,opened,dense,allU,boundary⟩ := specialize op conn faith hy hr descended
  refine ⟨q,opened,dense,?_⟩
  intro a ha b hb cy cr pa pb same
  apply identify S C pa pb
  intro j
  apply Complex.ofReal_injective
  apply mul_left_cancel₀ ha.2
  have sy : output S a = output S b := by
    funext i
    simp only [output,same]
  have eq := boundary b hb cy cr j
  change eval (output S b) (p j) = eval (output S b) q * invariant C S b j at eq
  rw [← sy] at eq
  exact (allU a ha.1 j).symm.trans eq

#print axioms specialize_optics

/-- Each of the 21 scalar optical invariants is read at tick zero or one.
The full 17-tick theorem of optical descent supplies these coordinates. -/
def faceTag : Fin 3 → Bool → Tag
  | 0, false => .firstX
  | 0, true => .firstY
  | 1, false => .secondX
  | 1, true => .secondY
  | 2, false => .thirdX
  | 2, true => .thirdY

def glassTag : Fin 3 → Tag
  | 0 => .firstGlass
  | 1 => .secondGlass
  | 2 => .thirdGlass

def slot : Coordinate → Fin 17 × Tag
  | .first i y => (0,faceTag i y)
  | .following i y => (1,faceTag i y)
  | .index i => (0,glassTag i)
  | .point y => (0,if y then .entryY else .entryX)
  | .slope y => (0,if y then .slopeY else .slopeX)
  | .distance => (0,.screenDistance)
  | .gap => (0,.spacing)

variable {G : Type} [Field G]

theorem from_slices (op : IsOpen U) (conn : IsPreconnected U)
    {ψ : (U → ℂ) →ₐ[ℂ] K} (faith : Faithful ψ)
    (S : ScannerMap E) (C : Chart ℝ)
    (hy : ∀ i, AnalyticOnNhd ℝ (fun x => output S x i) U)
    (hr : ∀ j, AnalyticOnNhd ℝ (fun x => invariant C S x j) U)
    [Algebra (observed ψ (output S)) G]
    [FiniteDimensional (observed ψ (output S)) G]
    (ι : G →ₐ[observed ψ (output S)] K)
    (X : Fin 17 → Tick G)
    (link : ∀ j, ι (value (X (slot j).1) (slot j).2) = image ψ (invariant C S) j)
    (slices : ∀ (f g : G →ₐ[observed ψ (output S)]
          AlgebraicClosure (observed ψ (output S))), f ≠ g → ∀ k,
      Nonempty (SliceWitness (liftTick f (X k)) (liftTick g (X k)))) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ U | atRecord (output S) q x ≠ 0}
      IsOpen V ∧ U ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ closure U,
        (∀ i, ContinuousWithinAt (fun x => output S x i) U b) →
        (∀ j, ContinuousWithinAt (fun x => invariant C S x j) U b) →
        Physical C (S.native a) (S.beam a) → Admitted C (S.native b) (S.beam b) →
        S.record a = S.record b → S.native a = S.native b ∧ S.beam a = S.beam b := by
  apply specialize_optics op conn faith S C hy hr
  have : CharZero ↥(observed ψ (output S)) :=
    ⟨by
      intro m n e
      have eq : (m : ℂ) = (n : ℂ) := by
        apply (algebraMap ℂ (observed ψ (output S))).injective
        rw [map_natCast,map_natCast]
        exact e
      exact Nat.cast_injective (R := ℂ) eq⟩
  obtain ⟨q,eq⟩ := descend17 (F := ↥(observed ψ (output S))) X slices
  intro j
  rw [← link j, ← eq (slot j), ι.commutes]
  exact (q (slot j)).property

#print axioms from_slices
end Wedge.Specialization
end
