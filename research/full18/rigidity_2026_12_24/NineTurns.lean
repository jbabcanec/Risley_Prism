import TenthDesign

/-! Countability despite arbitrary aliases. Keep the integer lift of
each of the eleven angles in addition to the finite graph data. -/
noncomputable section
namespace Wedge.Nine
open Set Wedge.AnalyticOptics Wedge.Witness Wedge.Readout.RealClock
open Wedge.Specialization Wedge.Sampling Wedge.Candidates Wedge.Tenth
set_option maxHeartbeats 1800000

theorem turn_equal {x y : Params} (same : hardware x = hardware y)
    (j : Fin 11) (k : ℤ)
    (a : full (turnAngle j x - (k:ℝ)*(2*Real.pi)))
    (b : full (turnAngle j y - (k:ℝ)*(2*Real.pi))) :
    x (turnIndex j) = y (turnIndex j) := by
  have eq : turnAngle j x = turnAngle j y :=
    circleInjective (by linarith [a.1,b.2]) (by linarith [b.1,a.2]) (circle_eq same j)
  by_cases h : j.val < 3
  · simp only [turnAngle,if_pos h] at eq
    exact mul_left_cancel₀ (by positivity) eq
  simpa only [turnAngle,if_neg h,one_mul] using eq

theorem countable_native {S : Set Params}
    (h : ∀ i : Slot, Set.Finite ((fun x => hardware x i) '' S)) :
    S.Countable := by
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
  have ex (x : Params) (j : Fin 11) :
      ∃ k : ℤ, full (turnAngle j x - (k : ℝ) * (2*Real.pi)) := by
    obtain ⟨k,hk,_⟩ := existsUnique_sub_zsmul_mem_Ico
      (show 0 < 2 * Real.pi by positivity) (turnAngle j x) 0
    exact ⟨k,by simpa only [zsmul_eq_mul,zero_add,mem_Ico,full] using hk⟩
  choose z hz using ex
  let f : S → (∀ i, T i) × (Fin 11 → ℤ) :=
    fun x => ⟨fun i => ⟨hardware x.val i, x.val,x.property,rfl⟩,z x.val⟩
  have hf : Function.Injective f := by
    intro x y e
    have same : hardware x.val = hardware y.val := by
      funext i
      exact congrArg Subtype.val (congrFun (congrArg Prod.fst e) i)
    have eq (j : Fin 11) : z x.val j = z y.val j := congrFun (congrArg Prod.snd e) j
    have cover : ∀ i : Fin 18, (∃ j, turnIndex j = i) ∨ (∃ j, linearIndex j = i) := by
      decide
    apply Subtype.ext
    funext i
    rcases cover i with ⟨j,rfl⟩ | ⟨j,rfl⟩
    · exact turn_equal same j _ (hz x.val j) (by rw [eq]; exact hz y.val j)
    · exact Complex.ofReal_injective (congrFun same (.linear j))
  exact hf.countable

/-- The nine-point fiber is countable without a speed or phase prior. -/
theorem all_turns {s : ℝ} (hs : 0 < s) :
    ∃ G : Set Params, IsOpen G ∧ G ⊆ generators s ∧ generators s ⊆ closure G ∧
      ∀ x ∈ G, Set.Countable {y ∈ Record.domain (Sampling.clock s 9) |
        indicesAtLeastOne y ∧ Record.trace (Sampling.clock s 9) x = Record.trace (Sampling.clock s 9) y} := by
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
    have h := countable_native (fin _ hx)
    refine (h.preimage inj).mono ?_
    rintro y ⟨hy,one,same⟩
    refine ⟨(domain_eq s y 9).mpr hy,?_,?_⟩
    · intro i
      rw [index_eq]
      exact one i
    · rwa [trace_eq,trace_eq]

#print axioms turn_equal
#print axioms countable_native
#print axioms all_turns
end Wedge.Nine
