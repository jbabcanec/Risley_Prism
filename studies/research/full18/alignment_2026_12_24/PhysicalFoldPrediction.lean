import PhysicalFoldLimit
import PhysicalFoldUnique
noncomputable section
open Filter Topology
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics
set_option maxHeartbeats 1800000

variable {t : ℝ} {H : Full → Plane} {C : ℕ → Full → Plane} {R : Full → Plane} {P : Series}

theorem polynomial_near (a : Actual t H C R P) :
    ∀ᶠ x in 𝓝 (point t), ∃ S : ℝ → Plane, ContinuousAt S 0 ∧
      ∀ᶠ z in 𝓝 (0:ℝ), limitMap z x = polyRem (fun i => C i (0,x)) S 9 z := by
  let g := fun y : Coord × ℝ => ((y.2,(0:ℝ)),y.1)
  have c : Continuous g := by unfold g; fun_prop
  have e : Tendsto g (𝓝 (point t,0)) (𝓝 (center t)) := c.tendsto _
  have d := e.eventually ((limiting_near a).and (a.2.2.1.2.2.2.and
    a.2.2.1.2.1.eventually_analyticAt))
  rw [nhds_prod_eq] at d
  filter_upwards [d.curry] with x hx
  let S := fun z => R (g (x,z))
  have h : ContinuousAt S 0 := by
    have rg := hx.self_of_nhds.2.2.continuousAt
    have h' : ContinuousAt (fun z => g (x,z)) 0 :=
      c.continuousAt.comp (continuousAt_const.prodMk continuousAt_id)
    exact rg.tendsto.comp h'.tendsto
  refine ⟨S,h,?_⟩
  filter_upwards [hx] with z hz
  have c0 (i : ℕ) : C i (g (x,z)) = C i (0,x) := by
    have b := a.2.2.1.2.2.1 i 0 (g (x,z))
    simp only [rescale,g,mul_zero] at b
    exact b.symm
  have h0 : H (g (x,z)) = limitMap z x := hz.1
  rw [← h0,hz.2.1]
  unfold polyRem
  simp only [c0]
  rfl

theorem coeff_near (a : Actual t H C R P) (p : Predicts t) :
    ∀ᶠ x in 𝓝 (point t), ∀ i < 9, C i (0,x) = predictPlane t x i := by
  filter_upwards [polynomial_near a] with x hx
  obtain ⟨S,c,e⟩ := hx
  obtain ⟨T,b,d⟩ := p x
  exact poly_unique c b (((show ∀ᶠ z in 𝓝 (0:ℝ),
    polyRem (fun i => C i (0,x)) S 9 z = polyRem (predictPlane t x) T 9 z by
      filter_upwards [e,d] with z hz dz
      exact hz.symm.trans dz)).filter_mono nhdsWithin_le_nhds)

theorem assemble_near (a : Actual t H C R P) (p : Predicts t) :
    ∀ᶠ x in 𝓝 (point t), ∀ i : Idx, assemble C (0,x) i = prediction t x i := by
  filter_upwards [coeff_near a p] with x hx
  intro i
  unfold assemble
  split_ifs with h
  · rw [hx _ h]
    rfl
  · rw [hx (i.val-9) (by omega)]
    simp only [predictPlane,Nat.sub_add_cancel (by omega : 9 ≤ i.val)]

#print axioms polynomial_near
#print axioms coeff_near
#print axioms assemble_near
end Wedge.Fold.Physical
