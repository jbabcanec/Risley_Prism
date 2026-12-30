import FoldChart

/-! The one remaining scalar coordinate detects distinct launch data. -/
noncomputable section
namespace Wedge.Fold
open Matrix
set_option maxHeartbeats 1500000

/-- A second derivative of the coordinate change contributes only a
Jacobian image. The critical height retains nonzero curvature. -/
theorem projected_second {t : ℝ} (ht : t*t = (disc:ℝ)) (v : Coord) {s : ℝ}
    (d : (raw t).mulVec v + ((pivot:ℝ)⁻¹)^2 • secondVector t = s • axis) :
    s ≠ 0 := by
  have p := congrArg (fun y : Coord => left t ⬝ᵥ y) d
  change left t ⬝ᵥ ((raw t).mulVec v + ((pivot:ℝ)⁻¹)^2 • secondVector t) =
    left t ⬝ᵥ (s • axis) at p
  rw [dotProduct_add,dotProduct_mulVec,(certificate ht).leftLine,zero_dotProduct,
    zero_add,dotProduct_smul,dotProduct_smul,smul_eq_mul,smul_eq_mul] at p
  have n : (pivot:ℝ) ≠ 0 := by exact_mod_cast checkedS.2.1
  intro e
  rw [e,zero_mul] at p
  exact mul_ne_zero (pow_ne_zero _ (inv_ne_zero n)) (hessian_test ht) p

/-- Equal original outputs at two distinct chart points force different
incident x-coordinate parameters, independently of the map's regularity. -/
theorem beam_distinct {F : Coord → Coord} {x y : Coord}
    (ne : F x + shift x ≠ F y + shift y) (h : F x = F y) : x 16 ≠ y 16 := by
  intro e
  apply ne
  change F x + (x 16) • axis = F y + (y 16) • axis
  rw [e,h]

theorem recover_height {F : Coord → Coord} {x z : Coord}
    (e : F x + shift x = z) : F x = z - (x 16) • axis := by
  exact eq_sub_iff_add_eq.mpr e

#print axioms projected_second
#print axioms beam_distinct
#print axioms recover_height
end Wedge.Fold
