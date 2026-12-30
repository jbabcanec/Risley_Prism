import ArbitraryConnected
import ArbitraryJacobian
import LowerValues
import TenthBounds

/-! A rank witness only needs to be found once per schedule. A record
set with interior suffices for this, even if the given realizations use
unit indices. -/
noncomputable section
namespace Wedge.Arbitrary
open Set Filter Topology Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Fold Wedge.Specialization
set_option maxRecDepth 4000
set_option maxHeartbeats 1600000
variable {τ : Fin 9 → ℝ} {P : Set Parameters}

def RankWitness (τ : Fin 9 → ℝ) : Prop :=
  ∃ x ∈ openNine τ, Function.Injective (fderiv ℝ (trace τ) x)

theorem rank_perturb {x : Parameters} (dx : x ∈ domain τ)
    (idx : indicesAtLeastOne x) (reg : Function.Injective (fderiv ℝ (trace τ) x)) :
    RankWitness τ := by
  let F := flattened τ
  have det (z : Parameters) : (jac F z).det ≠ 0 ↔ Function.Injective (fderiv ℝ F z) := by
    rw [← jac_mulVec F z, Matrix.mulVec_injective_iff_isUnit,Matrix.isUnit_iff_isUnit_det,
      isUnit_iff_ne_zero]
  have nz : (jac F x).det ≠ 0 := (det x).mpr ((flat_regular dx).mpr reg)
  let p : ℝ → Parameters := fun t i => x i + t
  have q : Tendsto p (𝓝[>] 0) (𝓝 x) := by
    have c : Continuous p := continuous_pi fun _ => continuous_const.add continuous_id
    have e : p 0 = x := by funext i; simp [p]
    exact e ▸ (show Tendsto p (𝓝[>] 0) (𝓝 (p 0)) from (c.continuousWithinAt))
  have dc : Tendsto (fun y => (jac F y).det) (𝓝 x) (𝓝 (jac F x).det) :=
    jac_cont (flatAnalytic τ) x dx
  have nc : Tendsto (fun t => (jac F (p t)).det) (𝓝[>] 0) (𝓝 (jac F x).det) := dc.comp q
  have near : ∀ᶠ t in 𝓝[>] (0:ℝ), p t ∈ domain τ ∧ (jac F (p t)).det ≠ 0 :=
    (q.eventually ((finiteChart τ).1.eventually_mem dx)).and
      (nc.eventually_ne nz)
  obtain ⟨t,⟨dt,nt⟩,ht⟩ := (near.and self_mem_nhdsWithin).exists
  refine ⟨p t,⟨dt,?_⟩,(flat_regular dt).mp ((det _).mp nt)⟩
  intro i
  change 1 < ((unpack x).rotor i).glass + t
  exact (idx i).trans_lt (lt_add_of_pos_right _ ht)

theorem rank_of_open_image (idx : ∀ x ∈ P, indicesAtLeastOne x)
    (h : (interior (trace τ '' (P ∩ domain τ))).Nonempty) :
    RankWitness τ := by
  by_contra hn
  have sub : trace τ '' (P ∩ domain τ) ⊆ trace τ '' {x ∈ domain τ |
      ¬ Function.Injective (fderiv ℝ (trace τ) x)} := by
    rintro _ ⟨x,⟨hx,dx⟩,rfl⟩
    exact ⟨x,⟨dx,fun i => hn (rank_perturb dx (idx _ hx) i)⟩,rfl⟩
  have e := interior_mono sub
  rw [trace_critical_empty τ] at e
  exact h.ne_empty (eq_empty_of_subset_empty e)

theorem rank_of_multiple (idx : ∀ x ∈ P, indicesAtLeastOne x)
    (h : Multiple τ P) : RankWitness τ := by
  obtain ⟨x,hx,_,_,_,_,r,_⟩ := from_ambiguity h
  exact rank_perturb hx.2 (idx _ hx.1) r

theorem regular_nine (w : RankWitness τ) :
    IsOpen (regular (flattened τ) (openNine τ)) ∧
      openNine τ ⊆ closure (regular (flattened τ) (openNine τ)) := by
  obtain ⟨x,hx,r⟩ := w
  exact regular_dense (fun y hy => flatAnalytic τ y hy.1) openNine_open preconnected
    ⟨x,hx,(flat_regular hx.1).mpr r⟩

#print axioms rank_perturb
#print axioms rank_of_open_image
#print axioms rank_of_multiple
#print axioms regular_nine
end Wedge.Arbitrary
