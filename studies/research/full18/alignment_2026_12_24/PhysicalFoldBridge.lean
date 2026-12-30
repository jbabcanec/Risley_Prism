import PhysicalFoldDomain
import PhysicalFoldNormalize
import LowerTaylor
import LowerRegular

/-! Connect the physical normalization to the certified fold and
discard all critical values before passing to local inverse branches. -/
noncomputable section
open Filter Topology Set Matrix
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

def Extension (time : Fin 9 → ℝ) (t : ℝ) : Prop :=
  ∃ (F : Full → Coord) (P : Series),
    HasFPowerSeriesAt F P (center t) ∧
    (∀ᶠ w in 𝓝 (center t), 0 < w.1.1 → 0 < w.1.2 → F w = normalized time w) ∧
    (∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) ∧
    P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t

variable {time : Fin 9 → ℝ} {B t : ℝ}

theorem multiple_of_extension (distinct : Function.Injective time) (hB : 0 < B)
    (ht : t*t = (disc:ℝ)) (ext : Extension time t) : Multiple time (prior B) := by
  obtain ⟨F,P,h,a,d,q⟩ := ext
  let ok := fun w : Full => allowed time B w ∧
    (0 < w.1.1 → 0 < w.1.2 → F w = normalized time w)
  have valid : ∀ᶠ w in 𝓝 (center t), ok w := (allowed_near t time hB).and a
  refine reduction distinct ht valid h.hasStrictFDerivAt ?_ (series_taylor h d q) ?_
  · intro v
    exact d v
  · apply Filter.Eventually.of_forall
    intro p sp ep
    refine ⟨fun x => pack (p,x),base time p,?_⟩
    intro x hx
    refine ⟨⟨hx.1.2 sp ep,hx.1.1.1⟩,congrArg Prod.fst (beam hx.1.1.2),?_⟩
    rw [hx.2 sp ep]
    exact decoded distinct sp.ne' ep.ne'

theorem regular_of_extension (distinct : Function.Injective time) (hB : 0 < B)
    (ht : t*t = (disc:ℝ)) (ext : Extension time t) :
    RegularMultiple time (prior B) :=
  regular_multiple (prior_open B) (multiple_of_extension distinct hB ht ext)

#print axioms multiple_of_extension
#print axioms regular_of_extension
end Wedge.Fold.Physical
