import TimesTamePropagation

/-! Local finiteness of labels in the ambient trial space. A label
cannot accumulate at a point with strict rays and regular rival,
including a point on the diagonal. -/
noncomputable section
namespace Wedge.Tame
open Set Filter Topology TopologicalSpace Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Tenth Wedge.Arbitrary Wedge.Fold Wedge.GlobalReduction
set_option maxHeartbeats 2200000
set_option maxRecDepth 5000
variable {τ : Times} {P : Set Parameters}

variable {I : Set ℝ} {p : Trials}

def safe (τ : Times) (p : Trials) : Prop :=
  p.1 ∈ domain τ ∧ p.2.1 ∈ domain τ ∧ Function.Injective (fderiv ℝ (flattened τ) p.2.1) ∧
    valid p.1 p.2.2 ∧ valid p.2.1 p.2.2

theorem time_gap {x y : Parameters} {t : ℝ} (vx : valid x t) (vy : valid y t)
    (empty : interior (matchAt x y) = ∅) :
    ∀ᶠ s in 𝓝 t, s ∈ matchAt x y → s = t := by
  by_cases eq : posn x t = posn y t
  · exact isolated empty ⟨vx,vy,eq⟩
  have ne : ∀ᶠ s in 𝓝 t, posn x s ≠ posn y s :=
    ((analytic_time vx).continuousAt.sub (analytic_time vy).continuousAt).tendsto.eventually_ne
      (sub_ne_zero.mpr eq) |>.mono fun _ h => sub_ne_zero.mp h
  exact ne.mono fun _ n h => (n h.2.2).elim

theorem local_label (proof17 : GenericIdentification) (w : RankWitness τ)
    (sub : P ⊆ unrestricted) (hp : safe τ p) :
    ∃ Z : Set Trials, IsOpen Z ∧ p ∈ Z ∧
      ∀ s : ℝ, ∀ q ∈ Z ∩ incidence P τ I, q ∈ carrier (incidence P τ I) s → s = p.2.2 := by
  let E := incidence P τ I
  obtain ⟨dx,dy,inj,vx,vy⟩ := hp
  by_cases eq : trace τ p.1 = trace τ p.2.1
  · obtain ⟨a⟩ := window dx dy eq inj vx vy
    by_cases any : ∃ s, (interior (fiber E a.box s)).Nonempty
    · obtain ⟨s,m⟩ := any
      obtain ⟨x,good,mx⟩ := (dense_of_mem_residual (exceptional proof17 w)).exists_mem_open
        isOpen_interior m
      obtain ⟨y,e,b⟩ := interior_subset mx
      have idy := a.right y b.2.1 x e.2.1.2.2.2.2.2
      have r : a.g x ∈ rivals unrestricted τ x := by
        rw [idy]
        exact ⟨sub e.2.1.1,sub e.2.1.2.1,e.2.1.2.2⟩
      have g : suitable τ x := Classical.byContradiction good
      have ray := a.rays x b.1 _ a.near.2.2
      obtain ⟨J,j,oj,tj⟩ := mem_nhds_iff.mp (time_gap ray.1 ray.2 (g _ r).2)
      have o : IsOpen {q : Trials | q.2.2 ∈ J} := oj.preimage continuous_snd.snd
      refine ⟨a.box ∩ _,a.box_open.inter o,⟨a.near,tj⟩,?_⟩
      rintro t q ⟨⟨cq,jq⟩,_⟩ h
      have mt : t ∈ J := (carrier_time h) ▸ (show q.2.2 ∈ J from jq)
      exact j mt ((a.spread (P:=P) (I:=I) (h a.box a.box_open cq)).2 x b.1)
    refine ⟨a.box,a.box_open,a.near,?_⟩
    exact fun t q h a' => (any ⟨t,a' a.box a.box_open h.1⟩).elim
  have aa : ContinuousAt (fun q : Trials => trace τ q.1) p :=
    ((finiteChart τ).2 _ dx).continuousAt.comp (f:=Prod.fst) continuous_fst.continuousAt
  have bb : ContinuousAt (fun q : Trials => trace τ q.2.1) p :=
    ((finiteChart τ).2 _ dy).continuousAt.comp (f:=fun q : Trials => q.2.1)
      continuous_snd.fst.continuousAt
  have ne : ∀ᶠ q in 𝓝 p, trace τ q.1 ≠ trace τ q.2.1 :=
    (aa.sub bb).tendsto.eventually_ne (sub_ne_zero.mpr eq) |>.mono fun _ h => sub_ne_zero.mp h
  obtain ⟨Z,b,o,m⟩ := mem_nhds_iff.mp ne
  exact ⟨Z,o,m,fun _ _ h _ => (b h.1 h.2.2.1.2.2.2.2.2).elim⟩

#print axioms time_gap
#print axioms local_label
end Wedge.Tame
