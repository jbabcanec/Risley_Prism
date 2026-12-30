import SpecFraction
/-!
After clearing one denominator in the output ring, the identities hold on
the full chart. Relative continuity extends them to an individual boundary
competitor without needing a regular Jacobian or a nonzero wedge there.
-/
noncomputable section
namespace Wedge.Specialization
open Filter Topology MvPolynomial

variable {E K I J : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Field K] [Algebra ℂ K] {U : Set E}

theorem generic_nonzero {f : E → ℂ} (op : IsOpen U) (conn : IsPreconnected U)
    (ana : AnalyticOnNhd ℝ f U) (non : ∃ x ∈ U, f x ≠ 0) :
    let V := {x ∈ U | f x ≠ 0}
    IsOpen V ∧ U ⊆ closure V := by
  obtain ⟨z,hz,nz⟩ := non
  refine ⟨?_,?_⟩
  · apply isOpen_iff_mem_nhds.mpr
    intro x hx
    exact (op.eventually_mem hx.1).and ((ana x hx.1).continuousAt.eventually_ne hx.2)
  · intro x hx
    rw [mem_closure_iff_frequently]
    by_contra bad
    have eq : f =ᶠ[𝓝 x] (fun _ => (0 : ℂ)) := by
      filter_upwards [op.mem_nhds hx, not_frequently.mp bad] with y hy no
      exact Classical.byContradiction fun ne => no ⟨hy,ne⟩
    exact nz (ana.eqOn_of_preconnected_of_eventuallyEq
      analyticOnNhd_const conn hx eq hz)

theorem specialize [Fintype J] (op : IsOpen U) (conn : IsPreconnected U)
    {ψ : (U → ℂ) →ₐ[ℂ] K} (faith : Faithful ψ)
    {y : E → I → ℂ} {r : E → J → ℂ}
    (hy : ∀ i, AnalyticOnNhd ℝ (fun x => y x i) U)
    (hr : ∀ j, AnalyticOnNhd ℝ (fun x => r x j) U)
    (descended : ∀ j, image ψ r j ∈ observed ψ y) :
    ∃ (p : J → MvPolynomial I ℂ) (q : MvPolynomial I ℂ),
      let V := {x ∈ U | atRecord y q x ≠ 0}
      IsOpen V ∧ U ⊆ closure V ∧
      (∀ x ∈ U, ∀ j, atRecord y (p j) x = atRecord y q x * r x j) ∧
      (∀ b ∈ closure U, (∀ i, ContinuousWithinAt (fun x => y x i) U b) →
        (∀ j, ContinuousWithinAt (fun x => r x j) U b) →
        ∀ j, atRecord y (p j) b = atRecord y q b * r b j) := by
  obtain ⟨p,q,nz,rel⟩ := common (v := image ψ y) (w := image ψ r) descended
  have witness : ∃ x ∈ U, atRecord y q x ≠ 0 := by
    by_contra bad
    apply nz
    rw [← image_eval]
    have e : restrict U (atRecord y q) = 0 := by
      funext x
      exact Classical.byContradiction fun h => bad ⟨x.val,x.property,h⟩
    rw [e,map_zero]
  have identity (j : J) : ∀ x ∈ U, atRecord y (p j) x = atRecord y q x * r x j := by
    let f := fun x => atRecord y (p j) x - atRecord y q x * r x j
    have a : AnalyticOnNhd ℝ f U :=
      (analytic_eval hy _).sub ((analytic_eval hy _).mul (hr j))
    have zero : ψ (restrict U f) = 0 := by
      change ψ (restrict U (atRecord y (p j)) -
        restrict U (atRecord y q) * restrict U (fun x => r x j)) = 0
      rw [map_sub,map_mul,image_eval,image_eval,rel]
      exact sub_self _
    exact fun x hx => sub_eq_zero.mp (faith f a zero x hx)
  obtain ⟨opened,dense⟩ := generic_nonzero op conn (analytic_eval hy q) witness
  refine ⟨p,q,opened,dense,fun x hx j => identity j x hx,?_⟩
  intro b hb cy cr j
  have : NeBot (𝓝[U] b) := mem_closure_iff_nhdsWithin_neBot.mp hb
  apply tendsto_nhds_unique_of_eventuallyEq (continuous_eval cy (p j))
    ((continuous_eval cy q).mul (cr j))
  filter_upwards [self_mem_nhdsWithin] with x hx
  exact identity j x hx

#print axioms generic_nonzero
#print axioms specialize
end Wedge.Specialization
end
