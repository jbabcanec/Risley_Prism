import ClockKernel

/-! A differentiable family of alternative explanations obeys a rigid
first-order constraint, even without a regularity assumption at its image. -/
noncomputable section
open Matrix Module
namespace Wedge.ClockKernel
open Wedge.NativeRank

def projectSpeed : V →ₗ[ℝ] Triple where
  toFun v i := v (speed i)
  map_add' := by intros; rfl
  map_smul' := by intros; rfl

theorem full_inj {J : Native} (r : J.rank = 18) : Function.Injective J.mulVecLin := by
  apply LinearMap.ker_eq_bot.mp
  have e := J.mulVecLin.finrank_range_add_finrank_ker
  change finrank ℝ (LinearMap.range J.mulVecLin) = 18 at r
  rw [r, finrank_pi, Fintype.card_fin] at e
  apply Eq.symm
  refine Submodule.eq_of_le_of_finrank_eq bot_le ?_
  rw [finrank_bot]
  exact @Nat.add_left_cancel 18 _ _ e.symm

variable {X Y : Native} {D : Rows} {c : ℝ}

/-- The same linear equivalence acts on both triples. It is a conclusion,
not one of the hypotheses on the relation between the two Jacobians. -/
theorem common_block (hx : ClockLaw X D c) (hy : ClockLaw Y D c) (hc : c ≠ 0)
    (r : X.rank = 18) (s : (fromCols X (D * X)).rank = 33)
    (L : V →ₗ[ℝ] V) (change : ∀ v, X *ᵥ v = Y *ᵥ L v) :
    Function.Bijective L ∧ Function.Injective Y.mulVecLin ∧
    ∃ C : Triple ≃ₗ[ℝ] Triple, ∀ p,
      L (push speed p) = push speed (C p) ∧
      L (push phase p) = push phase (C p) := by
  have hinj : Function.Injective L := by
    intro u v eq
    apply full_inj r
    change X *ᵥ u = X *ᵥ v
    rw [change, change, eq]
  have onto := LinearMap.injective_iff_surjective.mp hinj
  let E := LinearEquiv.ofBijective L ⟨hinj, onto⟩
  have back (u : V) : X *ᵥ E.symm u = Y *ᵥ u := by
    rw [change]
    change Y *ᵥ E (E.symm u) = Y *ᵥ u
    rw [E.apply_symm_apply]
  refine ⟨⟨hinj,onto⟩,?_,?_⟩
  · intro u v h
    apply E.symm.injective
    apply full_inj r
    change X *ᵥ E.symm u = X *ᵥ E.symm v
    rw [back,back]
    exact h
  let B := projectSpeed.comp (E.symm.toLinearMap.comp (push speed))
  have block (p : Triple) :
      E.symm (push speed p) = push speed (B p) ∧
      E.symm (push phase p) = push phase (B p) := by
    have eq : X *ᵥ E.symm (push speed p) =
        c • (D * X) *ᵥ E.symm (push phase p) := by
      rw [back, ← mulVec_mulVec, back, mulVec_mulVec, action hy]
    obtain ⟨q,hs,hp⟩ := (characterize hx hc s _ _).mp eq
    have hq : B p = q := by
      funext i
      change E.symm (push speed p) (speed i) = q i
      rw [hs, push_at speed_inj]
    rw [hq]
    exact ⟨hs,hp⟩
  have bi : Function.Injective B := by
    intro p q h
    have h1 := (block p).1
    rw [h, ← (block q).1] at h1
    have h2 := E.symm.injective h1
    funext i
    simpa only [push_at speed_inj] using congrFun h2 (speed i)
  let T := LinearEquiv.ofBijective B ⟨bi, LinearMap.injective_iff_surjective.mp bi⟩
  refine ⟨T.symm, fun p => ?_⟩
  have h := block (T.symm p)
  rw [show B (T.symm p) = p from T.apply_symm_apply p] at h
  constructor
  · change E (push speed p) = _
    rw [← h.1, E.apply_symm_apply]
  · change E (push phase p) = _
    rw [← h.2, E.apply_symm_apply]

#print axioms full_inj
#print axioms common_block
end Wedge.ClockKernel

