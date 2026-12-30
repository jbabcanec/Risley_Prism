import TimesTen
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.Analytic

/-! Local analytic graph for a regular competing scanner. Time remains
an independent variable. Both rays are strict throughout the chosen
open product neighborhood. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

variable {t : ℝ} {x y : Parameters}

theorem analytic_branch (dx : x ∈ domain τ) (dy : y ∈ domain τ)
    (eq : trace τ x = trace τ y) (inj : Function.Injective (fderiv ℝ (flattened τ) y)) :
    ∃ g : Parameters → Parameters, AnalyticAt ℝ g x ∧ g x = y ∧
      ∀ᶠ z in 𝓝 y, ∀ a, trace τ a = trace τ z → g a = z := by
  let F := flattened τ
  let L := (fderiv ℝ F y).toLinearMap
  have sur : Function.Surjective L := LinearMap.injective_iff_surjective.mp inj
  let e := (LinearEquiv.ofBijective L ⟨inj,sur⟩).toContinuousLinearEquiv
  have d : HasStrictFDerivAt F (e : Parameters →L[ℝ] Parameters) y :=
    (flatAnalytic τ y dy).hasStrictFDerivAt
  let H := d.toOpenPartialHomeomorph F
  have src : y ∈ H.source := d.mem_toOpenPartialHomeomorph_source
  have left : H.symm (F y) = y := H.left_inv src
  have a : AnalyticAt ℝ H.symm (F y) := by
    apply H.analyticAt_symm (i:=e) (H.map_source src)
    · rw [H.left_inv src]
      exact flatAnalytic τ y dy
    · rw [H.left_inv src]
      rfl
  have xy : F x = F y := congrArg coord eq
  refine ⟨H.symm ∘ F,a.comp_of_eq (flatAnalytic τ x dx) xy,?_,?_⟩
  · rw [Function.comp_apply,xy,left]
  filter_upwards [H.open_source.eventually_mem src] with z hz
  intro u same
  rw [Function.comp_apply,show F u = F z from congrArg coord same]
  exact H.left_inv hz

theorem posn_analytic (h : valid x t) :
    AnalyticAt ℝ (fun z => posn z t) x :=
  Scanner.screenAnalytic (snapshotAnalytic (unpackAnalytic x) h.1 t) h.2

structure Window (τ : Times) (x y : Parameters) (t : ℝ) where
  g : Parameters → Parameters
  U : Set Parameters
  V : Set Parameters
  J : Set ℝ
  ou : IsOpen U
  ov : IsOpen V
  oj : IsOpen J
  near : x ∈ U ∧ y ∈ V ∧ t ∈ J
  connected : IsPreconnected U
  right : ∀ z ∈ V, ∀ a, trace τ a = trace τ z → g a = z
  analytic : AnalyticOnNhd ℝ g U
  rays : ∀ a ∈ U, ∀ s ∈ J, valid a s ∧ valid (g a) s

theorem window (dx : x ∈ domain τ) (dy : y ∈ domain τ)
    (eq : trace τ x = trace τ y) (inj : Function.Injective (fderiv ℝ (flattened τ) y))
    (vx : valid x t) (vy : valid y t) : Nonempty (Window τ x y t) := by
  obtain ⟨g,a,e,inv⟩ := analytic_branch dx dy eq inj
  obtain ⟨V,v,o,m⟩ := mem_nhds_iff.mp inv
  have c : ContinuousAt (fun p : Parameters × ℝ => (g p.1,p.2)) (x,t) :=
    (a.continuousAt.comp continuousAt_fst).prodMk continuousAt_snd
  have h : ∀ᶠ p : Parameters × ℝ in 𝓝 (x,t), valid p.1 p.2 ∧ valid (g p.1) p.2 :=
    (localExposure.1.eventually_mem vx).and
      (c.eventually (localExposure.1.eventually_mem (show valid (g x) t by rwa [e])))
  obtain ⟨A,na,B,nb,s⟩ := mem_nhds_prod_iff.mp h
  obtain ⟨J,j,oj,mj⟩ := mem_nhds_iff.mp nb
  obtain ⟨r,pos,sub⟩ := Metric.mem_nhds_iff.mp (inter_mem na a.eventually_analyticAt)
  refine ⟨⟨g,Metric.ball x r,V,J,Metric.isOpen_ball,o,oj,
    ⟨Metric.mem_ball_self pos,m,mj⟩,(convex_ball x r).isPreconnected,
    fun _ hz => v hz,fun _ hu => (sub hu).2,?_⟩⟩
  exact fun z hz u hu => s (show (z,u) ∈ A ×ˢ B from ⟨(sub hz).1,j hu⟩)

#print axioms analytic_branch
#print axioms posn_analytic
#print axioms window
end Wedge.Tame
