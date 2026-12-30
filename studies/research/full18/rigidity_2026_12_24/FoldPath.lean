import FoldParam
import FoldHeight
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! The central inverse curve has the normalized null vector as its
tangent. Local admissibility is pulled back from the normalized chart. -/
noncomputable section
open Filter Topology
namespace Wedge.Fold
variable {F : Full → Coord} {D E : Full →L[ℝ] Full} {d : Full →L[ℝ] Coord}
    {p : Full} {g : Full → Full} {t : ℝ}

def central (g : Full → Full) (z : Full) (v : ℝ) := (g (z.1,z.2+v • axis)).2

theorem center_derivative (ht : t*t = (disc : ℝ))
    (spatial : ∀ v : Coord, d (0,v) = direction t v)
    (inv : Bundle F p d g E) :
    HasDerivAt (central g (together F p)) ((pivot:ℝ)⁻¹ • right t) 0 := by
  let z := together F p
  have path : HasDerivAt (fun u : ℝ => (z.1,z.2+u • axis)) ((0,axis):Full) 0 := by
    have he : (fun u : ℝ => (z.1,z.2+u • axis)) =
        (fun u : ℝ => z + u • ((0,axis):Full)) := by
      funext u
      apply Prod.ext
      · simp
      · rfl
    rw [he]
    simpa only [one_smul] using
      (((hasDerivAt_id' (0:ℝ)).smul_const ((0,axis):Full)).const_add z)
  have dg : HasFDerivAt g E (z.1,z.2+(0:ℝ) • axis) := by
    simp only [zero_smul,add_zero]
    exact inv.2.1.hasFDerivAt
  have du := dg.comp_hasDerivAt (0:ℝ) path
  have dt := (ContinuousLinearMap.snd ℝ Scales Coord).hasFDerivAt.comp_hasDerivAt (0:ℝ) du
  have ht' := (block_axis ht spatial _ (inv.2.2.1 (0,axis))).2.2
  rw [← ht']
  exact dt

theorem chart_stable {allowed : Full → Prop} (ha : ∀ᶠ x in 𝓝 p, allowed x)
    (inv : Bundle F p d g E) :
    ∀ᶠ w in 𝓝 (together F p),
      chartGood F allowed (fun z => (g z).2) w ∧ ContinuousAt (fun z => (g z).2) w := by
  have keep : ∀ᶠ w in 𝓝 (together F p), allowed (g w) := by
    apply inv.2.1.continuousAt.eventually
    rwa [inv.1]
  filter_upwards [keep,inv.2.2.2] with w hw h
  have f : (g w).1 = w.1 := by exact (congrArg Prod.fst h.1 : (together F (g w)).1 = w.1)
  have eq : (w.1,(g w).2) = g w := by rw [← f]
  exact ⟨⟨by change allowed (w.1,(g w).2); rwa [eq],by
    change F (w.1,(g w).2) + shift (g w).2 = w.2
    rw [eq]
    exact congrArg Prod.snd h.1⟩,h.2.snd⟩

#print axioms center_derivative
#print axioms chart_stable
end Wedge.Fold
