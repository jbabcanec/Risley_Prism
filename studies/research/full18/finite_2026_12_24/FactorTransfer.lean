import FactorPrepared
import FactorTime
noncomputable section
namespace Wedge.Local
open Set Filter Topology
set_option maxHeartbeats 2000000
set_option maxRecDepth 4000
variable {E : Type} [NormedAddCommGroup E]

variable {p : E} {T f g : E → ℝ}

/-- Replacing a zero set away from the central level does not affect
the conclusion on locally constant values. -/
theorem Isolates.off_level (c : Continuous T)
    (same : ∀ᶠ z in 𝓝 p, T z ≠ T p → (f z = 0 ↔ g z = 0))
    (h : Isolates p T g) : Isolates p T f := by
  filter_upwards [h,same,same.eventually_nhds] with z hz eq near
  intro zf loc
  by_contra ne
  apply ne
  apply hz ((eq ne).mp zf)
  filter_upwards [near,loc,(c.continuousAt (x := z)).eventually_ne ne] with w hw wloc nw
  exact fun gw => wloc ((hw nw).mpr gw)

/-- Transfer local isolation through a continuous section. -/
theorem Isolates.section_map {F : Type} [NormedAddCommGroup F]
    {L : F → E} {R : E → F} (c : Continuous L) (d : Continuous R)
    (id : ∀ z, L (R z) = z) (h : Isolates (R p) (T ∘ L) (f ∘ L)) :
    Isolates p T f := by
  filter_upwards [(d.tendsto p).eventually h] with z hz
  intro zf loc
  have near : Tendsto L (𝓝 (R z)) (𝓝 z) := by
    simpa only [id] using c.tendsto (R z)
  have out := hz (by simpa only [Function.comp_apply,id] using zf) (by
    simpa only [Function.comp_apply,id] using near.eventually loc)
  simpa only [Function.comp_apply,id] using out

/-- Time is nowhere locally constant on an open set. -/
theorem isolate_zero {x : E} {t : ℝ} {f : E × ℝ → ℝ}
    (h : ∀ᶠ z in 𝓝 (x,t), f z = 0) : Isolates (x,t) Prod.snd f := by
  filter_upwards [h.eventually_nhds] with z hz
  intro _ loc
  have L : Tendsto (fun r : ℝ => (z.1,r)) (𝓝[>] z.2) (𝓝 z) :=
    (continuous_const.prodMk continuous_id).continuousAt.continuousWithinAt
  have up : ∀ᶠ r : ℝ in 𝓝[>] z.2, z.2 < r := self_mem_nhdsWithin
  obtain ⟨r,gt,zero,m⟩ := (up.and (L.eventually (hz.and loc))).exists
  exact (gt.ne (m zero).symm).elim

variable [NormedSpace ℝ E]

/-- It remains to treat a germ nonzero on the time slice. -/
theorem isolate_slice {x : E} {t : ℝ} {f : E × ℝ → ℝ}
    (a : AnalyticAt ℝ f (x,t))
    (step : ∀ g : E × ℝ → ℝ, AnalyticAt ℝ g (x,t) →
      (¬ ∀ᶠ y in 𝓝 x, g (y,t) = 0) → Isolates (x,t) Prod.snd g) :
    Isolates (x,t) Prod.snd f := by
  by_cases h : ∀ᶠ z in 𝓝 (x,t), f z = 0
  · exact isolate_zero h
  obtain ⟨g,ag,ng,eq⟩ := Factor.remove_time a h
  exact (step g ag ng).off_level continuous_snd eq

#print axioms Isolates.off_level
#print axioms Isolates.section_map
#print axioms isolate_zero
#print axioms isolate_slice
end Wedge.Local
