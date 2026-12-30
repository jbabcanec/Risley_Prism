import FoldChart
import Mathlib.Analysis.Calculus.FDeriv.Prod

/-! Joint inverse chart for the two small positive scales and all
eighteen input coordinates. The scales are preserved exactly by the
change of variables. No choice of a nearby singular point is required. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold

abbrev Scales := ℝ × ℝ
abbrev Full := Scales × Coord
def together (F : Full → Coord) (w : Full) : Full := (w.1,F w + shift w.2)
def block (D : Full →L[ℝ] Coord) : Full →L[ℝ] Full :=
  (ContinuousLinearMap.fst ℝ Scales Coord).prod
    (D + shift.comp (ContinuousLinearMap.snd ℝ Scales Coord))

variable {t : ℝ} {D : Full →L[ℝ] Coord}
variable (ht : t*t = (disc : ℝ)) (spatial : ∀ v : Coord, D (0,v) = direction t v)
include ht spatial

theorem block_bijective : Function.Bijective (block D) := by
  suffices hi : Function.Injective (block D).toLinearMap from
    ⟨hi,LinearMap.injective_iff_surjective.mp hi⟩
  apply LinearMap.ker_eq_bot.mp
  rw [LinearMap.ker_eq_bot']
  rintro ⟨s,x⟩ h
  have hs : s = 0 := congrArg Prod.fst h
  subst s
  have hx : D (0,x) + shift x = 0 := congrArg Prod.snd h
  rw [spatial] at hx
  have he : x = 0 := (chart_bijective ht).1 (hx.trans (map_zero _).symm)
  rw [he]
  rfl

theorem block_axis (v : Full) (e : block D v = (0,axis)) :
    v.1 = 0 ∧ v.2 16 = 1 ∧ v.2 = (pivot:ℝ)⁻¹ • right t := by
  obtain ⟨s,x⟩ := v
  have hs : s = 0 := congrArg Prod.fst e
  subst s
  have h : D (0,x) + shift x = axis := congrArg Prod.snd e
  rw [spatial] at h
  exact ⟨rfl,beam_axis ht x h⟩

def Bundle (F : Full → Coord) (x : Full) (D : Full →L[ℝ] Coord)
    (g : Full → Full) (E : Full →L[ℝ] Full) : Prop :=
  g (together F x) = x ∧
  HasStrictFDerivAt g E (together F x) ∧
  (∀ v, block D (E v) = v) ∧
  (∀ᶠ w in 𝓝 (together F x), together F (g w) = w ∧ ContinuousAt g w)

theorem joint_inverse {F : Full → Coord} {x : Full} (h : HasStrictFDerivAt F D x) :
    ∃ g E, Bundle F x D g E := by
  let A := (LinearEquiv.ofBijective (block D).toLinearMap
    (block_bijective ht spatial)).toContinuousLinearEquiv
  have hd : HasStrictFDerivAt (together F) (A : Full →L[ℝ] Full) x := by
    exact (ContinuousLinearMap.fst ℝ Scales Coord).hasStrictFDerivAt.prodMk
      (h.add (shift.comp (ContinuousLinearMap.snd ℝ Scales Coord)).hasStrictFDerivAt)
  let g := hd.localInverse (together F) A x
  refine ⟨g,(A.symm : Full →L[ℝ] Full),hd.eventually_left_inverse.self_of_nhds,
    hd.to_localInverse,fun v => A.apply_symm_apply v,?_⟩
  let e := hd.toOpenPartialHomeomorph (together F)
  have mem : together F x ∈ e.target := e.map_source (hd.mem_toOpenPartialHomeomorph_source)
  filter_upwards [hd.eventually_right_inverse,e.open_target.mem_nhds mem] with w he hw
  exact ⟨he,e.symm.continuousAt hw⟩

#print axioms block_bijective
#print axioms block_axis
#print axioms joint_inverse
end Wedge.Fold
