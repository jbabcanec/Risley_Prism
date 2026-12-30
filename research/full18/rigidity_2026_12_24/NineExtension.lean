import SpecFinite

/-! Analytic extension of the cleared equations from a nonempty open
subchart to a larger connected chart before specialization. Adapted
from SpecFinite, retaining its nonzero leading coefficient. -/
noncomputable section
namespace Wedge.Specialization
open Filter Topology
variable {E K I : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Field K] [Algebra ℂ K] {U D : Set E}
set_option maxHeartbeats 1500000

theorem finite_extended {ψ : (U → ℂ) →ₐ[ℂ] K} (faith : Faithful ψ) {V : Set E}
    (op : IsOpen U) (ne : U.Nonempty) (incl : U ⊆ V)
    (conn : IsPreconnected V) (larger : V ⊆ D)
    {y : E → I → ℂ} {r : E → ℂ}
    (hy : ∀ i, AnalyticOnNhd ℝ (fun x => y x i) D)
    (hr : AnalyticOnNhd ℝ r D)
    (alg : IsAlgebraic (observed ψ y) (ψ (restrict U r))) :
    ∃ d : MvPolynomial I ℂ, MvPolynomial.aeval (image ψ y) d ≠ 0 ∧
      ∀ a, atRecord y d a ≠ 0 →
      Set.Finite (r '' {b ∈ D | b ∈ closure V ∧ y a = y b}) := by
  classical
  obtain ⟨p,hp,root⟩ := alg
  let w : ↥p.support → K := fun i => ↑(p.coeff i.val)
  obtain ⟨c,q,nz,eq⟩ := common (v := image ψ y) (w := w)
    (fun i => (p.coeff i.val).property)
  let k : ↥p.support := ⟨p.natDegree,Polynomial.natDegree_mem_support_of_nonzero hp⟩
  have lead : MvPolynomial.aeval (image ψ y) (c k) ≠ 0 := by
    rw [eq]
    apply mul_ne_zero nz
    exact fun h => (Polynomial.mem_support_iff.mp k.property) (Subtype.ext h)
  let R : E → ℂ := ∑ j : ↥p.support, atRecord y (c j) * r ^ j.val
  have ana : AnalyticOnNhd ℝ R D :=
    Finset.analyticOnNhd_sum _ (fun j _ => (analytic_eval hy (c j)).mul (hr.pow j.val))
  have zero : ψ (restrict U R) = 0 := by
    have res : restrict U R =
        ∑ j : ↥p.support, restrict U (atRecord y (c j)) * (restrict U r) ^ j.val := by
      funext x
      simp only [restrict,R,Finset.sum_apply,Pi.mul_apply,Pi.pow_apply]
    rw [res,map_sum]
    simp only [map_mul,map_pow,image_eval,eq,mul_assoc,← Finset.mul_sum]
    have sr : ∑ j : ↥p.support, w j * ψ (restrict U r) ^ j.val = 0 := by
      rw [Polynomial.aeval_def,Polynomial.eval₂_eq_sum,Polynomial.sum_def] at root
      exact (Finset.sum_attach p.support
        (fun j => (algebraMap (observed ψ y) K) (p.coeff j) * ψ (restrict U r) ^ j)).trans root
    rw [sr,mul_zero]
  have idU : ∀ x ∈ U, R x = 0 := faith R (fun x h => ana x (larger (incl h))) zero
  obtain ⟨z,hz⟩ := ne
  have germ : R =ᶠ[𝓝 z] (fun _ => (0 : ℂ)) := by
    filter_upwards [op.mem_nhds hz] with w hw
    exact idU w hw
  have idV : ∀ x ∈ V, R x = 0 := by
    intro x hx
    have localA : AnalyticOnNhd ℝ R V := fun y hy => ana y (larger hy)
    exact localA.eqOn_of_preconnected_of_eventuallyEq
      analyticOnNhd_const conn (incl hz) germ hx
  refine ⟨c k,lead,?_⟩
  intro a ha
  let P : Polynomial ℂ := ∑ j : ↥p.support,
    Polynomial.C (atRecord y (c j) a) * Polynomial.X ^ j.val
  have Pnz : P ≠ 0 := by
    intro e
    have atK := congrArg (fun z : Polynomial ℂ => z.coeff k.val) e
    change (∑ j : ↥p.support, Polynomial.C (atRecord y (c j) a) *
      Polynomial.X ^ j.val : Polynomial ℂ).coeff k.val = (0 : Polynomial ℂ).coeff k.val at atK
    rw [Polynomial.finsetSum_coeff,Finset.sum_eq_single k] at atK
    · simp only [Polynomial.coeff_C_mul_X_pow,if_true,Polynomial.coeff_zero] at atK
      exact ha atK
    · intro j _ diff
      rw [Polynomial.coeff_C_mul_X_pow, if_neg (fun h => diff (Subtype.ext h.symm))]
    · simp
  apply (Polynomial.finite_setOfPred_isRoot Pnz).subset
  rintro _ ⟨b,⟨hb,lim,same⟩,rfl⟩
  have : NeBot (𝓝[V] b) := mem_closure_iff_nhdsWithin_neBot.mp lim
  have atB : R b = 0 := by
    apply tendsto_nhds_unique_of_eventuallyEq
      ((ana b hb).continuousAt.continuousWithinAt (s := V)) (tendsto_const_nhds (x := (0 : ℂ)))
    filter_upwards [self_mem_nhdsWithin] with x hx
    exact idV x hx
  change Polynomial.eval (r b) P = 0
  simp only [P,Polynomial.eval_finsetSum,Polynomial.eval_mul,Polynomial.eval_C,
    Polynomial.eval_pow,Polynomial.eval_X,atRecord,same]
  simpa only [R,Finset.sum_apply,Pi.mul_apply,Pi.pow_apply,atRecord] using atB

#print axioms finite_extended
end Wedge.Specialization
end
