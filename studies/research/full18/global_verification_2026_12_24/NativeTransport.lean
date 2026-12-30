import WitnessTheorem
import LocalBranch
import SamplingClock

/-! From equality of actual Snell records to the identical phase and speed
differentials of an arbitrary competing differentiable family. -/
noncomputable section
open Filter Topology Matrix
namespace Wedge.ClockKernel
open Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics

theorem transfer {x : V} {f : V → V}
    (hy : f x ∈ Record.domain (Record.clock20 17))
    (hf : DifferentiableAt ℝ f x)
    (same : ∀ᶠ z in 𝓝 x, Record.trace (Record.clock20 17) z =
      Record.trace (Record.clock20 17) (f z)) (v : V) :
    jacobian x *ᵥ v = jacobian (f x) *ᵥ fderiv ℝ f x v := by
  funext i
  have agreement : output i =ᶠ[𝓝 x] (output i ∘ f) :=
    same.mono fun _ h => congrFun (readings_eq h) i
  rw [jacobian_apply, jacobian_apply, agreement.fderiv_eq,
    fderiv_comp x (output_diff hy i) hf]
  rfl

/-- No regularity assumption on the competing instrument's Jacobian.
Only the original scanner needs to lie on the generic rank locus.
An isolated pair of equal records does not satisfy the neighborhood premise. -/
theorem native_transport {x : V} {f : V → V}
    (hx : x ∈ Record.domain (Record.clock20 17)) (r : CorrectRanks x)
    (hy : f x ∈ Record.domain (Record.clock20 17))
    (hf : DifferentiableAt ℝ f x)
    (same : ∀ᶠ z in 𝓝 x, Record.trace (Record.clock20 17) z =
      Record.trace (Record.clock20 17) (f z)) :
    Function.Bijective (fderiv ℝ f x) ∧
    Function.Injective (jacobian (f x)).mulVecLin ∧
    ∃ C : Triple ≃ₗ[ℝ] Triple, ∀ p,
      fderiv ℝ f x (push speed p) = push speed (C p) ∧
      fderiv ℝ f x (push phase p) = push phase (C p) := by
  exact common_block (clock_law hx) (clock_law hy) (by positivity)
    r.1 r.2 (fderiv ℝ f x).toLinearMap (transfer hy hf same)

theorem generic_transport :
    ∃ G : Set V, IsOpen G ∧ G ⊆ allowed ∧ allowed ⊆ closure G ∧
    ∀ x ∈ G, ∀ f : V → V, f x ∈ Record.domain (Record.clock20 17) →
      DifferentiableAt ℝ f x →
      (∀ᶠ z in 𝓝 x, Record.trace (Record.clock20 17) z =
        Record.trace (Record.clock20 17) (f z)) →
      ∃ C : Triple ≃ₗ[ℝ] Triple, ∀ p,
        fderiv ℝ f x (push speed p) = push speed (C p) ∧
        fderiv ℝ f x (push phase p) = push phase (C p) := by
  obtain ⟨G,op,sub,dense,result⟩ := generic_local_nine
  refine ⟨G,op,sub,dense,?_⟩
  intro x hx f hy hf he
  have r := result x hx
  exact (native_transport (sub hx).1 ⟨r.1,r.2.1⟩ hy hf he).2.2

/-- First-order constraints follow from a persistent second branch at
a regular competitor without assuming any differentiable choice of matches. -/
theorem persistent_transport {x y : V}
    (hx : x ∈ PhysicalDomain) (r : CorrectRanks x)
    (hy : y ∈ PhysicalDomain) (ry : (jacobian y).rank = 18)
    (same : Record.trace (Record.clock20 17) x = Record.trace (Record.clock20 17) y)
    (h : Persistent x y) :
    ∃ L : V ≃ₗ[ℝ] V, ∃ C : Triple ≃ₗ[ℝ] Triple,
      (∀ v, jacobian x *ᵥ v = jacobian y *ᵥ L v) ∧
      ∀ p, L (push speed p) = push speed (C p) ∧
           L (push phase p) = push phase (C p) := by
  obtain ⟨f,fx,hd,he⟩ := select_branch hx hy ry same h
  subst y
  obtain ⟨bij,_,C,blocks⟩ := native_transport hx r hy hd he
  exact ⟨LinearEquiv.ofBijective (fderiv ℝ f x).toLinearMap bij, C,
    transfer hy hd he,blocks⟩

#print axioms persistent_transport
#print axioms transfer
#print axioms native_transport
#print axioms generic_transport
end Wedge.ClockKernel

namespace Wedge.Sampling
open Wedge.AnalyticOptics Wedge.Witness

def allowedAt (s : ℝ) : Set Record.Parameters :=
  {x ∈ Record.domain (clock s 17) | ∀ i : Fin 3, 1 < ((Record.unpack x).rotor i).glass}

theorem allowed_iff (s : ℝ) (x : Record.Parameters) :
    x ∈ allowedAt s ↔ scale (20 / s) x ∈ allowed := by
  have hg (i : Fin 3) :
      ((Record.unpack (scale (20 / s) x)).rotor i).glass =
      ((Record.unpack x).rotor i).glass := by
    have hi : ¬ ((Fin.castLE (by decide : 3 ≤ 18) i) + 9).val < 3 := by
      revert i
      decide
    simp only [Record.unpack, scale, if_neg hi]
  simp only [allowedAt, allowed, Set.mem_ofPred_eq, domain_eq, hg]

/-- A calibrated positive sample rate is arbitrary. The open dense set is
relative to the strict 17-sample chart with all indices greater than one. -/
theorem generic_nine_at_rate (s : ℝ) (hs : 0 < s) :
    ∃ G : Set Record.Parameters, IsOpen G ∧ G ⊆ allowedAt s ∧
      allowedAt s ⊆ closure G ∧
      ∀ x ∈ G, ∃ U : Set Record.Parameters, IsOpen U ∧ x ∈ U ∧
        U ⊆ Record.domain (clock s 17) ∧ Set.InjOn (Record.trace (clock s 9)) U := by
  obtain ⟨G,op,sub,dense,result⟩ := generic_local_nine
  refine ⟨scale (20 / s) ⁻¹' G,op.preimage (scale_continuous _),
    fun x hx => (allowed_iff s x).mpr (sub hx), ?_, ?_⟩
  · intro x hx
    have u := dense ((allowed_iff s x).mp hx)
    have im : scale (s / 20) '' G ⊆ scale (20 / s) ⁻¹' G := by
      rintro _ ⟨z,hz,rfl⟩
      change scale (20 / s) (scale (s / 20) z) ∈ G
      rwa [undo' hs]
    have q : scale (s / 20) (scale (20 / s) x) ∈ closure (scale (s / 20) '' G) :=
      image_closure_subset_closure_image (scale_continuous _) ⟨_,u,rfl⟩
    rw [undo hs] at q
    exact closure_mono im q
  · intro x hx
    obtain ⟨_,_,U,uo,ux,ud,inv⟩ := result (scale (20 / s) x) hx
    refine ⟨scale (20 / s) ⁻¹' U,uo.preimage (scale_continuous _),ux,
      fun y hy => (domain_eq s y 17).mp (ud hy), ?_⟩
    intro y hy z hz eq
    have h : scale (20 / s) y = scale (20 / s) z :=
      inv hy hz (by rw [trace_eq, trace_eq,eq])
    simpa only [undo hs] using congrArg (scale (s / 20)) h

#print axioms allowed_iff
#print axioms generic_nine_at_rate
end Wedge.Sampling

