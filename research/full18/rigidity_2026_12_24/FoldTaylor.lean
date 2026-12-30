import FoldContinuation
import Mathlib.Analysis.Calculus.Deriv.Slope

/-! The projected second jet follows from the ordinary second-order
expansion in raw coordinates. The inverse map need only have a first
derivative, since the linear term is killed by the certified left null. -/
noncomputable section
namespace Wedge.Fold
open Filter Topology Matrix
set_option maxHeartbeats 1800000

def tangent (t : ℝ) := (pivot:ℝ)⁻¹ • right t

def RawTaylor (F : Full → Coord) (x : Full) (t : ℝ) : Prop :=
  ∃ R : ℝ × Coord → Coord, ContinuousAt R (0,tangent t) ∧
    R (0,tangent t) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t ∧
    ∀ᶠ y in 𝓝 ((0:ℝ),tangent t),
      F (x.1,x.2 + y.1 • y.2) =
      F x + y.1 • (raw t).mulVec y.2 + y.1^2 • R y

theorem slope_path {c : ℝ → Coord} {v : Coord} (h : HasDerivAt c v 0) :
    ∃ k : ℝ → Coord, ContinuousAt k 0 ∧ k 0 = v ∧ ∀ u : ℝ, c u = c 0 + u • k u := by
  let k := Function.update (fun u : ℝ => u⁻¹ • (c (0+u) - c 0)) 0 v
  refine ⟨k,continuousAt_update_same.mpr (hasDerivAt_iff_tendsto_slope_zero.mp h),
    Function.update_self _ _ _,?_⟩
  intro u
  by_cases zero : u = 0
  · simp [zero]
  · unfold k
    rw [Function.update_of_ne zero,zero_add,smul_smul,mul_inv_cancel₀ zero,one_smul]
    abel

theorem raw_to_projected {F : Full → Coord} {x : Full} {t : ℝ}
    (ht : t*t = (disc:ℝ)) (h : RawTaylor F x t) : SecondJet F x t := by
  obtain ⟨E,ct,base,eq⟩ := h
  intro c hc dc
  obtain ⟨k,ck,k0,path⟩ := slope_path dc
  let q := fun u => (u,k u)
  have cq : ContinuousAt q 0 := continuousAt_id.prodMk ck
  have q0 : q 0 = (0,tangent t) := Prod.ext rfl k0
  have cE : ContinuousAt (fun u => E (q u)) 0 :=
    (show ContinuousAt E (q 0) by rwa [q0]).comp cq
  refine ⟨fun u => left t ⬝ᵥ E (q u),?_,?_,?_⟩
  · let f : Coord →ₗ[ℝ] ℝ :=
      { toFun := fun y => left t ⬝ᵥ y
        map_add' := fun y z => dotProduct_add _ _ _
        map_smul' := fun r y => dotProduct_smul _ _ _ }
    exact f.toContinuousLinearMap.continuous.continuousAt.comp cE
  · change left t ⬝ᵥ E (q 0) = _
    rw [q0,base,dotProduct_smul,smul_eq_mul]
    rfl
  · have near : Tendsto q (𝓝 0) (𝓝 ((0:ℝ),tangent t)) := q0 ▸ cq
    filter_upwards [near.eventually eq] with u e
    rw [path u,hc]
    change F (x.1,x.2+u • k u) = F x + u • (raw t).mulVec (k u) + u^2 • E (q u) at e
    rw [e,add_assoc,add_sub_cancel_left,dotProduct_add,dotProduct_smul,
      dotProduct_mulVec,(certificate ht).leftLine,zero_dotProduct,smul_zero,
      zero_add,dotProduct_smul,smul_eq_mul]

theorem raw_open_pairs {F : Full → Coord} {allowed : Full → Prop}
    {x : Full} {t : ℝ} {D : Full →L[ℝ] Coord}
    (ht : t*t = (disc:ℝ))
    (admissible : ∀ᶠ y in 𝓝 x, allowed y)
    (derivative : HasStrictFDerivAt F D x)
    (spatial : ∀ v : Coord, D (0,v) = direction t v)
    (h : RawTaylor F x t) :
    ∀ᶠ p in 𝓝 x.1, Double F allowed p :=
  open_pairs ht admissible derivative spatial (raw_to_projected ht h)

#print axioms slope_path
#print axioms raw_to_projected
#print axioms raw_open_pairs
end Wedge.Fold
