import FoldPath
import Mathlib.Tactic.Abel
import FoldInterval

/-! Open ambiguity from the derivative and the projected second jet
of a jointly normalized family. The expansion is needed only on the
central parameter slice. It does not contain an inverse-chart hypothesis.
The admissibility predicate can be an implication for positive scales. -/
noncomputable section
namespace Wedge.Fold
open Filter Topology Matrix
set_option maxHeartbeats 1800000

def curvature (t : ℝ) := ((pivot:ℝ)⁻¹)^2 / 2 * (left t ⬝ᵥ secondVector t)

def SecondJet (F : Full → Coord) (x : Full) (t : ℝ) : Prop :=
  ∀ c : ℝ → Coord, c 0 = x.2 →
    HasDerivAt c ((pivot:ℝ)⁻¹ • right t) 0 →
    ∃ a : ℝ → ℝ, ContinuousAt a 0 ∧ a 0 = curvature t ∧
    ∀ᶠ u in 𝓝 (0:ℝ), left t ⬝ᵥ (F (x.1,c u) - F x) = u^2*a u

theorem curvature_ne {t : ℝ} (ht : t*t = (disc:ℝ)) : curvature t ≠ 0 := by
  have n : (pivot:ℝ) ≠ 0 := by exact_mod_cast checkedS.2.1
  exact mul_ne_zero (div_ne_zero (pow_ne_zero _ (inv_ne_zero n)) (by norm_num))
    (hessian_test ht)

theorem open_pairs {F : Full → Coord} {allowed : Full → Prop}
    {x : Full} {t : ℝ} {D : Full →L[ℝ] Coord}
    (ht : t*t = (disc:ℝ))
    (admissible : ∀ᶠ y in 𝓝 x, allowed y)
    (derivative : HasStrictFDerivAt F D x)
    (spatial : ∀ v : Coord, D (0,v) = direction t v)
    (jet : SecondJet F x t) :
    ∀ᶠ p in 𝓝 x.1, Double F allowed p := by
  obtain ⟨g,E,inv⟩ := joint_inverse ht spatial derivative
  let z := together F x
  let c := central g z
  let a := fun v => (g v).2
  let s := (left t ⬝ᵥ axis) * curvature t
  have nz : s ≠ 0 := mul_ne_zero (left_nonzero t) (curvature_ne ht)
  have good := chart_stable admissible inv
  have cz : c 0 = x.2 := by
    change (g (z.1,z.2 + (0:ℝ) • axis)).2 = x.2
    rw [zero_smul,add_zero]
    exact congrArg Prod.snd inv.1
  obtain ⟨b,cont,b0,form⟩ := jet c cz (center_derivative ht spatial inv)
  apply from_extremum F allowed a s nz good
  have path : Tendsto (fun u : ℝ => (z.1,z.2+u • axis)) (𝓝 0) (𝓝 z) := by
    have cont : Continuous (fun u : ℝ => (z.1,z.2+u • axis)) :=
      continuous_const.prodMk (continuous_const.add (continuous_id.smul continuous_const))
    simpa only [zero_smul,add_zero] using cont.tendsto (0:ℝ)
  have cpos : ContinuousAt (fun u => b u * curvature t) 0 := cont.mul continuousAt_const
  have pos : 0 < b 0 * curvature t := by rw [b0,←sq];exact sq_pos_of_ne_zero (curvature_ne ht)
  filter_upwards [form,path.eventually good,cpos.eventually (lt_mem_nhds pos)]
    with u hu hg hp nonzero
  change 0 < b u * curvature t at hp
  have chart : F (x.1,c u) + c u 16 • axis = F x + x.2 16 • axis + u • axis := hg.1.2
  have eq : F (x.1,c u) - F x = ((u - c u 16) - (0 - c 0 16)) • axis := by
    rw [eq_sub_iff_add_eq.mpr chart,cz]
    simp only [sub_smul,zero_smul]
    abel
  rw [eq,dotProduct_smul,smul_eq_mul] at hu
  change s * (0 - c 0 16) < s * (u - c u 16)
  apply sub_pos.mp
  rw [← mul_sub]
  have val : s * (u - c u 16 - (0 - c 0 16)) = u^2*(b u * curvature t) := by
    rw [←mul_assoc,←hu]
    unfold s
    ring
  rw [val]
  exact mul_pos (sq_pos_of_ne_zero nonzero) hp

#print axioms curvature_ne
#print axioms open_pairs
end Wedge.Fold
