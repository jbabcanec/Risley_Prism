import PhysicalFoldInterpolate
import PhysicalFoldResidual
import PhysicalFoldBridge
noncomputable section
open Filter Topology Set Matrix
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

variable {time : Fin 9 → ℝ} {t B : ℝ}

/-- Optical expansion before any division. The coefficients are in
ascending order in the scaled timestamp. The remainder includes the
ninth power of each fixed timestamp, but neither small scale factor. -/
def Expansion (time : Fin 9 → ℝ) (t : ℝ) : Prop :=
  ∃ (C : Full → Coord) (R : Full → Nine) (P : Series),
    HasFPowerSeriesAt C P (center t) ∧ AnalyticAt ℝ R (center t) ∧
    (∀ᶠ w in 𝓝 (center t), residual time w =
      outputLinear time w.1.1 w.1.2 (C w) + (w.1.2^2 * w.1.1^9) • R w) ∧
    (∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) ∧
    P 2 (fun _ => liftDir (tangent t)) = (((pivot:ℝ)⁻¹)^2 / 2) • secondVector t

def repaired (d : Function.Injective time) (C : Full → Coord) (R : Full → Nine) (w : Full) :=
  C w + pad w.1.1 (invert d (R w))

variable {C : Full → Coord} {R : Full → Nine} {P : Series}

theorem repaired_zero (d : Function.Injective time) (x : Coord) :
    repaired d C R (0,x) = C (0,x) := by
  change C (0,x) + pad 0 (invert d (R (0,x))) = _
  rw [pad_zero,add_zero]

theorem analytic_repaired (d : Function.Injective time)
    (hc : HasFPowerSeriesAt C P (center t)) (hr : AnalyticAt ℝ R (center t)) :
    AnalyticAt ℝ (repaired d C R) (center t) := by
  have a := ((invert d).analyticAt _).comp hr
  have b : ∀ i : Fin 18, AnalyticAt ℝ (fun w => invert d (R w) i) (center t) :=
    (analyticAt_pi_iff (f := fun i w => invert d (R w) i)).mp a
  have h : AnalyticAt ℝ (fun w : Full => pad w.1.1 (invert d (R w))) (center t) := by
    apply AnalyticAt.pi (f := fun i (w : Full) => pad w.1.1 (invert d (R w)) i)
    intro i
    exact ((speed_analytic t).pow (9 - i.val % 9)).mul (b i)
  exact hc.analyticAt.add h

theorem repaired_spatial (d : Function.Injective time)
    (hc : HasFPowerSeriesAt C P (center t)) (hr : AnalyticAt ℝ R (center t))
    (h₁ : ∀ v : Coord, P 1 (fun _ => liftDir v) = (raw t).mulVec v) (v : Coord) :
    fderiv ℝ (repaired d C R) (center t) (0,v) = direction t v := by
  let g : Coord →L[ℝ] Full := (0 : Coord →L[ℝ] Scales).prod (ContinuousLinearMap.id ℝ Coord)
  have a := (analytic_repaired d hc hr).hasStrictFDerivAt.hasFDerivAt
  have b := a.comp (point t) g.hasFDerivAt
  have e : repaired d C R ∘ Prod.mk 0 = C ∘ Prod.mk 0 := funext fun x => repaired_zero d x
  rw [e] at b
  have eq := b.unique (hc.hasFDerivAt.comp (point t) g.hasFDerivAt)
  exact (DFunLike.congr_fun eq v).trans (h₁ v)

theorem repaired_taylor (d : Function.Injective time)
    (h : RawTaylor C (center t) t) :
    RawTaylor (repaired d C R) (center t) t := by
  obtain ⟨r,a,b,c⟩ := h
  refine ⟨r,a,b,?_⟩
  filter_upwards [c] with y hy
  simp only [center,repaired_zero]
  exact hy

theorem regular_of_expansion (d : Function.Injective time) (hB : 0 < B)
    (ht : t*t = (disc:ℝ)) (h : Expansion time t) : RegularMultiple time (prior B) := by
  obtain ⟨C,R,P,hc,hr,eq,h₁,h₂⟩ := h
  let ok := fun w : Full => allowed time B w ∧ residual time w =
    outputLinear time w.1.1 w.1.2 (C w) + (w.1.2^2 * w.1.1^9) • R w
  have valid : ∀ᶠ w in 𝓝 (center t), ok w := (allowed_near t time hB).and eq
  apply regular_multiple (prior_open B)
  refine reduction d ht valid (analytic_repaired d hc hr).hasStrictFDerivAt
    (repaired_spatial d hc hr h₁) (repaired_taylor d (series_taylor hc h₁ h₂)) ?_
  apply Filter.Eventually.of_forall
  intro p sp ep
  refine ⟨fun x => pack (p,x),base time p,?_⟩
  intro x hx
  refine ⟨⟨hx.1.2 sp ep,hx.1.1.1⟩,congrArg Prod.fst (beam hx.1.1.2),?_⟩
  rw [repaired,map_add,pad_inverse]
  exact sub_eq_iff_eq_add.mp hx.2

#print axioms analytic_repaired
#print axioms repaired_spatial
#print axioms repaired_taylor
#print axioms regular_of_expansion
end Wedge.Fold.Physical
