import FoldCertificate
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv
import Mathlib.Analysis.Normed.Module.FiniteDimension

/-! Add the incident x-direction coordinate to output row eight.
This rank-one change makes the derivative invertible while keeping
the other seventeen output coordinates fixed. -/
noncomputable section
namespace Wedge.Fold
open Matrix Filter Topology
abbrev Coord := Idx → ℝ
set_option maxHeartbeats 1500000

def axis : Coord := Pi.single 8 1
def shift : Coord →L[ℝ] Coord :=
  (ContinuousLinearMap.proj (16 : Idx)).smulRight axis

def direction (t : ℝ) : Coord →L[ℝ] Coord :=
  LinearMap.toContinuousLinearMap (raw t).mulVecLin

theorem left_nonzero (t : ℝ) : left t ⬝ᵥ axis ≠ 0 := by
  have h : (L 8).b = 0 ∧ (L 8).a ≠ 0 := by decide +kernel
  have p : ((L 8).a:ℝ) ≠ 0 := by exact_mod_cast h.2
  rw [axis,dotProduct_single,mul_one]
  change val t (L 8) ≠ 0
  simpa [val,h.1] using p

theorem chart_bijective {t : ℝ} (ht : t*t = (disc:ℝ)) :
    Function.Bijective (direction t + shift) := by
  have iff := LinearMap.injective_iff_surjective (f := (direction t + shift).toLinearMap)
  suffices hi : Function.Injective (direction t + shift).toLinearMap from ⟨hi,iff.mp hi⟩
  apply LinearMap.ker_eq_bot.mp
  rw [LinearMap.ker_eq_bot']
  intro x h
  change (raw t).mulVec x + (x 16) • axis = 0 at h
  have nz := left_nonzero t
  have p := congrArg (fun w : Coord => left t ⬝ᵥ w) h
  change left t ⬝ᵥ ((raw t).mulVec x + (x 16) • axis) = left t ⬝ᵥ 0 at p
  rw [dotProduct_add,dotProduct_mulVec,(certificate ht).leftLine,zero_dotProduct,
    zero_add,dotProduct_smul,dotProduct_zero,smul_eq_mul] at p
  have hx := (mul_eq_zero.mp p).resolve_right nz
  rw [hx,zero_smul,add_zero] at h
  rw [kernel_line ht x ((raw_null _).mp h),hx,zero_div,zero_smul]

theorem beam_axis {t : ℝ} (ht : t*t = (disc:ℝ)) (v : Coord)
    (e : (direction t + shift) v = axis) :
    v 16 = 1 ∧ v = ((pivot:ℝ)⁻¹) • right t := by
  have h₁ : (direction t + shift) (right t) = (pivot:ℝ) • axis := by
    change (raw t).mulVec (right t) + right t 16 • axis = _
    rw [(certificate ht).rightLine,zero_add]
    change val t (R 16) • axis = _
    rw [checkedS.1,vi]
  have p : (pivot:ℝ) ≠ 0 := by exact_mod_cast checkedS.2.1
  have vEq : v = ((pivot:ℝ)⁻¹) • right t := by
    apply (chart_bijective ht).1
    rw [e,map_smul,h₁,smul_smul,inv_mul_cancel₀ p,one_smul]
  refine ⟨?_,vEq⟩
  rw [vEq,Pi.smul_apply,smul_eq_mul]
  change (pivot:ℝ)⁻¹ * val t (R 16) = 1
  rw [checkedS.1,vi,inv_mul_cancel₀ p]

theorem chart {t : ℝ} (ht : t*t = (disc:ℝ)) (F : Coord → Coord) (x : Coord)
    (h : HasStrictFDerivAt F (direction t) x) :
    let G := fun y => F y + shift y
    ∃ g : Coord → Coord, DifferentiableAt ℝ g (G x) ∧
      (∀ᶠ y in 𝓝 x, g (G y) = y) ∧ (∀ᶠ z in 𝓝 (G x), G (g z) = z) := by
  let G := fun y => F y + shift y
  let A := (LinearEquiv.ofBijective (direction t + shift).toLinearMap (chart_bijective ht)).toContinuousLinearEquiv
  have hd : HasStrictFDerivAt G (A : Coord →L[ℝ] Coord) x := h.add shift.hasStrictFDerivAt
  let g := HasStrictFDerivAt.localInverse G A x hd
  exact ⟨g,hd.to_localInverse.hasFDerivAt.differentiableAt,
    hd.eventually_left_inverse,hd.eventually_right_inverse⟩

#print axioms chart_bijective
#print axioms beam_axis
#print axioms chart
end Wedge.Fold
