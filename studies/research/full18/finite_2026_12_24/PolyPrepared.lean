import PolyIsolates
import FactorPrepared

/-! Passage from a scaled monic preparation to local isolation. No
regularity of the horizontal observable T is needed for this step. -/
noncomputable section
namespace Wedge.Local
open Set Filter Topology
open scoped BigOperators
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000

def Preparation : Prop :=
  ∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
    (p : E) (f : E × ℝ → ℝ), AnalyticAt ℝ f (p,0) →
    (¬ ∀ᶠ r : ℝ in 𝓝 0, f (p,r) = 0) →
    ∃ (r : ℝ) (m : ℕ) (c : Fin m → E → ℝ), r ≠ 0 ∧
      (∀ i, AnalyticAt ℝ (c i) p) ∧
      ∀ᶠ z in 𝓝 (p, (0:ℝ)), f (z.1, r * z.2) = 0 ↔
        z.2 ^ m + ∑ i : Fin m, c i z.1 * z.2 ^ i.val = 0

theorem prepared_of_preparation (H : Preparation) : Prepared := by
  intro E _ _ _ p T ih f af nz
  obtain ⟨r,m,c,ne,ac,h⟩ := H p f af nz
  let L (z : E × ℝ) := (z.1,r * z.2)
  let R (z : E × ℝ) := (z.1,z.2 / r)
  have left : ∀ z, L (R z) = z := by
    intro z
    simp only [L,R,mul_div_cancel₀ _ ne]
  have from_center : Tendsto R (𝓝 (p,0)) (𝓝 (p,0)) := by
    have con : Continuous R := by unfold R; fun_prop
    simpa only [R,zero_div] using con.tendsto (p,0)
  have here := poly_isolates ih m c ac
  filter_upwards [from_center.eventually here, from_center.eventually h,
    from_center.eventually h.eventually_nhds] with z hz eq near
  intro root same
  apply hz
  · apply eq.mp
    change f (L (R z)) = 0
    rw [left]
    exact root
  · have con : Continuous L := by unfold L; fun_prop
    have maps : Tendsto L (𝓝 (R z)) (𝓝 z) := by
      simpa only [left] using con.tendsto (R z)
    filter_upwards [near,maps.eventually same] with w hw s
    intro pw
    exact s (hw.mpr pw)

#print axioms prepared_of_preparation
end Wedge.Local
