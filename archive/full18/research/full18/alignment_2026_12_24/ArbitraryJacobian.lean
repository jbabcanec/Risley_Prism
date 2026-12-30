import LowerSard
import RankPersistence
import TenthCompact

/-! Analytic rank and critical records in native dimension. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Matrix Filter Topology Wedge.AnalyticOptics.Record
set_option maxHeartbeats 1400000
variable {D G : Set Parameters} {f : Parameters → Parameters}

def jac (f : Parameters → Parameters) (x : Parameters) :=
  LinearMap.toMatrix' (fderiv ℝ f x).toLinearMap

theorem jac_mulVec (f : Parameters → Parameters) (x : Parameters) :
    (jac f x).mulVec = (fderiv ℝ f x : Parameters → Parameters) := by
  funext v
  exact LinearMap.toMatrix'_mulVec _ v

theorem jac_analytic (h : AnalyticOnNhd ℝ f D) (i j : Fin 18) :
    AnalyticOnNhd ℝ (fun x => jac f x i j) D := by
  intro x hx
  let ev := ContinuousLinearMap.apply ℝ Parameters (Pi.single j 1 : Parameters)
  have a : AnalyticAt ℝ (fun y => fderiv ℝ f y (Pi.single j 1)) x :=
    (ev.analyticAt _).comp (h x hx).fderiv
  simp only [jac,LinearMap.toMatrix'_apply]
  exact (analyticAt_pi_iff (f := fun k y => fderiv ℝ f y (Pi.single j 1) k)).mp a i

theorem jac_cont (h : AnalyticOnNhd ℝ f D) (x : Parameters) (hx : x ∈ D) :
    ContinuousAt (fun z => (jac f z).det) x := by
  have hJ : ContinuousAt (jac f) x :=
    tendsto_pi_nhds.mpr fun i => tendsto_pi_nhds.mpr fun j =>
      (jac_analytic h i j x hx).continuousAt
  have det : Continuous (fun M : Matrix (Fin 18) (Fin 18) ℝ => M.det) :=
    continuous_id.matrix_det
  exact det.continuousAt.comp hJ

def regular (f : Parameters → Parameters) (D : Set Parameters) :=
  {x ∈ D | Function.Injective (fderiv ℝ f x)}

theorem regular_dense (h : AnalyticOnNhd ℝ f D) (op : IsOpen D)
    (conn : IsPreconnected D) (w : (regular f D).Nonempty) :
    IsOpen (regular f D) ∧ D ⊆ closure (regular f D) := by
  obtain ⟨x,hx,inj⟩ := w
  have r := Persistence.generic_rank op conn (jac f) (jac_analytic h)
    ⟨x,hx,by rw [jac_mulVec]; exact inj⟩
  simpa only [regular,jac_mulVec] using r

def criticalRecords (f : Parameters → Parameters) (D : Set Parameters) :=
  f '' {x ∈ D | ¬ Function.Injective (fderiv ℝ f x)}

theorem critical_cover (h : AnalyticOnNhd ℝ f D) (op : IsOpen D) :
    IsSigmaCompact (criticalRecords f D) := by
  let C := {x ∈ D | ¬ Function.Injective (fderiv ℝ f x)}
  have eq : C = {z | ∃ x ∈ D, (jac f x).det = 0 ∧ id x = z} := by
    ext z
    simp only [C,mem_ofPred_eq,id_eq,exists_eq_right_right]
    rw [← jac_mulVec f z,Matrix.mulVec_injective_iff_isUnit,
      Matrix.isUnit_iff_isUnit_det,isUnit_iff_ne_zero,not_not]
  have cover : IsSigmaCompact C := by
    rw [eq]
    exact Tenth.compactIncidence D op.isLocallyClosed _ (fun _ => (0:ℝ))
      (jac_cont h) (fun _ _ => continuousAt_const) id continuous_id
  exact cover.image_of_continuousOn (fun x hx => (h x hx.1).continuousAt.continuousWithinAt)

#print axioms regular_dense
#print axioms critical_cover
end Wedge.Arbitrary
