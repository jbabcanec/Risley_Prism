import NineOnly
import RateWindow

/-! Native parameters from the nine-only graph. The unwrapping is
the proof of GraphPrior for the truncated graph, whose extra spot
entries are copies of an observed position. -/
noncomputable section
namespace Wedge.Nine
open Wedge.AnalyticOptics Wedge.Witness Wedge.Readout.RealClock
open Wedge.Specialization Wedge.Sampling
open Wedge.Candidates (window windowAt window_at index_eq)
open Real
set_option maxHeartbeats 1800000
theorem circle_eq {x y : Record.Parameters}
    (same : hardware x = hardware y) (j : Fin 11) :
    circle (turnAngle j x) = circle (turnAngle j y) := by
  have h₁ : ((cos (turnAngle j x) : ℝ) : ℂ) = ((cos (turnAngle j y) : ℝ) : ℂ) :=
    congrFun same (.turn j false)
  have h₂ : ((sin (turnAngle j x) : ℝ) : ℂ) = ((sin (turnAngle j y) : ℝ) : ℂ) :=
    congrFun same (.turn j true)
  exact Prod.ext (Complex.ofReal_injective h₁) (Complex.ofReal_injective h₂)

theorem angle_eq {x y : Record.Parameters} (wx : window x) (wy : window y)
    (same : hardware x = hardware y) (j : Fin 11) :
    x (turnIndex j) = y (turnIndex j) := by
  have e := circle_eq same j
  have a := wx j
  have b := wy j
  by_cases first : j.val < 3
  · simp only [if_pos first] at a b
    have cc : Wedge.Readout.RealClock.clock (x (turnIndex j)) =
        Wedge.Readout.RealClock.clock (y (turnIndex j)) := by
      simp only [turnAngle, if_pos first] at e
      simpa only [Wedge.Readout.RealClock.clock, stepAngle, div_mul_eq_mul_div] using e
    obtain ⟨ax,bx⟩ := abs_lt.mp a
    obtain ⟨ay,by'⟩ := abs_lt.mp b
    apply clockWindow _ _ cc <;> linarith
  simp only [if_neg first] at a b
  simp only [turnAngle, if_neg first, one_mul] at e
  by_cases az : 6 ≤ j.val ∧ j.val < 9
  · rw [if_pos az] at a b
    exact fullInjective a b e
  rw [if_neg az] at a b
  apply circleInjective _ _ e
  · linarith only [a.1,b.2,Real.pi_pos]
  · linarith only [a.2,b.1,Real.pi_pos]

theorem graph_injective : Set.InjOn hardware {x | window x} := by
  intro x wx y wy same
  have ang := angle_eq wx wy same
  have lin (j : Fin 7) : x (linearIndex j) = y (linearIndex j) :=
    Complex.ofReal_injective (congrFun same (.linear j))
  have cover : ∀ i : Fin 18, (∃ j, turnIndex j = i) ∨ (∃ j, linearIndex j = i) := by
    decide
  funext i
  rcases cover i with ⟨j,rfl⟩ | ⟨j,rfl⟩
  · exact ang j
  · exact lin j

theorem finite_native {S : Set Record.Parameters}
    (h : ∀ i : Slot, Set.Finite ((fun x => hardware x i) '' S)) :
    Set.Finite {x ∈ S | window x} := by
  classical
  let : Finite Slot := by
    let f : ((Fin 11 × Bool) ⊕ Fin 7 ⊕ Fin 34) → Slot :=
      Sum.elim (fun b => .turn b.1 b.2) (Sum.elim Slot.linear Slot.spot)
    apply Finite.of_surjective f
    intro x
    cases x with
    | turn i b => exact ⟨.inl (i,b),rfl⟩
    | linear j => exact ⟨.inr (.inl j),rfl⟩
    | spot j => exact ⟨.inr (.inr j),rfl⟩
  let T (i : Slot) := (fun x => hardware x i) '' S
  let tf : ∀ i, Finite (T i) := fun i => (h i).to_subtype
  let f : {x // x ∈ S ∧ window x} → (∀ i, T i) :=
    fun x i => ⟨hardware x.val i, x.val,x.property.1,rfl⟩
  have hf : Function.Injective f := by
    intro x y e
    apply Subtype.ext
    apply graph_injective x.property.2 y.property.2
    funext i
    exact congrArg Subtype.val (congrFun e i)
  exact Finite.of_injective f hf


def generators (s : ℝ) : Set Params :=
  {x ∈ Record.domain (Sampling.clock s 9) |
    ∀ i, 1 < ((Record.unpack x).rotor i).glass}

def solutions (s : ℝ) (x : Params) : Set Params :=
  {y ∈ Record.domain (Sampling.clock s 9) |
    indicesAtLeastOne y ∧ windowAt s y ∧
    Record.trace (Sampling.clock s 9) x = Record.trace (Sampling.clock s 9) y}

theorem generators_iff (s : ℝ) (x : Params) :
    x ∈ generators s ↔ Sampling.scale (20/s) x ∈ openNine := by
  simp only [generators,openNine,domainNine,Set.mem_ofPred_eq,domain_eq,index_eq]

theorem native_finite {s : ℝ} (hs : 0 < s) :
    ∃ G : Set Params, IsOpen G ∧ G ⊆ generators s ∧ generators s ⊆ closure G ∧
      ∀ x ∈ G, Set.Finite (solutions s x) := by
  obtain ⟨V,op,dense,sub,fin⟩ := finite_nine_only
  refine ⟨Sampling.scale (20/s) ⁻¹' V,op.preimage (scale_continuous _),
    fun x hx => (generators_iff s x).mpr (sub hx),?_,?_⟩
  · intro x hx
    have u := dense ((generators_iff s x).mp hx)
    have im : Sampling.scale (s/20) '' V ⊆ Sampling.scale (20/s) ⁻¹' V := by
      rintro _ ⟨z,hz,rfl⟩
      change Sampling.scale (20/s) (Sampling.scale (s/20) z) ∈ V
      rwa [undo' hs]
    have q : Sampling.scale (s/20) (Sampling.scale (20/s) x) ∈ closure (Sampling.scale (s/20) '' V) :=
      image_closure_subset_closure_image (scale_continuous _) ⟨_,u,rfl⟩
    rw [undo hs] at q
    exact closure_mono im q
  · intro x hx
    have inj : Function.Injective (Sampling.scale (20/s)) :=
      Function.LeftInverse.injective (undo hs)
    have h := finite_native (fin _ hx)
    refine (h.preimage inj.injOn).subset ?_
    rintro y ⟨hy,one,w,same⟩
    refine ⟨⟨(domain_eq s y 9).mpr hy,?_,?_⟩,window_at hs w⟩
    · intro i
      rw [index_eq]
      exact one i
    · rwa [trace_eq,trace_eq]

#print axioms graph_injective
#print axioms finite_native
#print axioms generators_iff
#print axioms native_finite
end Wedge.Nine
