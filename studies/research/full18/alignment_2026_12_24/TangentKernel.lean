import ClockKernel
/-! Rank 33 forces matching phase and speed variations to
share the same three components over any field. -/
noncomputable section
open Matrix Module
namespace Wedge.Tangent
open Wedge.NativeRank
variable {K : Type} [Field K]

def push (K : Type) [Field K] (f : Fin 3 → Fin 18) : (Fin 3 → K) →ₗ[K] (Fin 18 → K) where
  toFun p := ∑ j : Fin 3, p j • Pi.single (f j) (1 : K)
  map_add' := by
    intro p q
    simp [add_smul, Finset.sum_add_distrib]
  map_smul' := by
    intro c p
    simp [Finset.smul_sum, smul_smul]

theorem push_at {f : Fin 3 → Fin 18} (hf : Function.Injective f)
    (p : (Fin 3 → K)) (i : Fin 3) : push K f p (f i) = p i := by
  simp [push, Finset.sum_apply, Pi.single_apply, hf.eq_iff]

theorem speed_inj : Function.Injective speed := by
  intro i j h
  exact Fin.ext (congrArg (fun k : Fin 18 => k.val) h)

theorem phase_inj : Function.Injective phase := by
  intro i j h
  have eq : i.val + 6 = j.val + 6 := congrArg Fin.val h
  exact Fin.ext (Nat.add_right_cancel eq)

def rel (c : K) : (Fin 3 → K) →ₗ[K] (Pair → K) where
  toFun p := Sum.elim (push K speed p) (-(c • push K phase p))
  map_add' := by
    intro p q
    funext i
    cases i <;> simp [smul_add, add_comm]
  map_smul' := by
    intro x p
    funext i
    cases i <;> simp [smul_smul, mul_assoc, mul_left_comm]

theorem rel_injective (c : K) : Function.Injective (rel c) := by
  intro p q h
  funext j
  have eq : push K speed p (speed j) = push K speed q (speed j) :=
    congrFun h (Sum.inl (speed j))
  simpa only [push_at speed_inj] using eq

def ClockLaw (J : Matrix (Fin 34) (Fin 18) K) (D : Matrix (Fin 34) (Fin 34) K) (c : K) :=
  ∀ (i : Fin 34) (j : Fin 3), J i (speed j) = c * (D*J) i (phase j)
variable {J : Matrix (Fin 34) (Fin 18) K} {D : Matrix (Fin 34) (Fin 34) K} {c : K}

theorem action (law : ClockLaw J D c) (p : (Fin 3 → K)) :
    J *ᵥ push K speed p = c • (D * J) *ᵥ push K phase p := by
  have basis (j : Fin 3) :
      J.mulVecLin (Pi.single (speed j) 1) =
        c • (D * J).mulVecLin (Pi.single (phase j) 1) := by
    funext i
    simpa [mulVec, dotProduct, Pi.single_apply, Matrix.mul_apply] using law i j
  change J.mulVecLin (∑ j : Fin 3, p j • Pi.single (speed j) (1 : K)) =
    c • (D * J).mulVecLin (∑ j : Fin 3, p j • Pi.single (phase j) (1 : K))
  rw [map_sum, map_sum, Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [map_smul, map_smul, basis, smul_comm]

theorem exact_kernel (law : ClockLaw J D c)
    (rank : (fromCols J (D * J)).rank ≥ 33) :
    LinearMap.range (rel c) = LinearMap.ker (fromCols J (D * J)).mulVecLin := by
  apply Submodule.eq_of_le_of_finrank_le
  · rintro _ ⟨p,rfl⟩
    rw [LinearMap.mem_ker, mulVecLin_apply]
    change fromCols J (D * J) *ᵥ Sum.elim (push K speed p) (-(c • push K phase p)) = 0
    rw [fromCols_mulVec_sumElim, mulVec_neg, mulVec_smul, action law, add_neg_cancel]
  · rw [LinearMap.finrank_range_of_inj (rel_injective c)]
    have h := (fromCols J (D * J)).mulVecLin.finrank_range_add_finrank_ker
    change finrank K (LinearMap.range (fromCols J (D * J)).mulVecLin) ≥ 33 at rank
    simp only [finrank_pi, Fintype.card_sum, Fintype.card_fin] at h
    rw [finrank_pi, Fintype.card_fin]
    exact Nat.le_of_add_le_add_left ((Nat.add_le_add_right rank _).trans (le_of_eq h))

theorem characterize (law : ClockLaw J D c) (hc : c ≠ 0)
    (rank : (fromCols J (D * J)).rank ≥ 33) (u v : Fin 18 → K) :
    J *ᵥ u = c • (D * J) *ᵥ v ↔
      ∃ p : (Fin 3 → K), u = push K speed p ∧ v = push K phase p := by
  constructor
  · intro h
    have hz : Sum.elim u (-(c • v)) ∈ LinearMap.range (rel c) := by
      rw [exact_kernel law rank, LinearMap.mem_ker, mulVecLin_apply,
        fromCols_mulVec_sumElim, mulVec_neg, mulVec_smul, h, add_neg_cancel]
    obtain ⟨p,hp⟩ := hz
    refine ⟨p, ?_, ?_⟩
    · exact funext fun i => (congrFun hp (Sum.inl i)).symm
    · funext i
      have e : -(c * push K phase p i) = -(c * v i) := congrFun hp (Sum.inr i)
      exact (mul_left_cancel₀ hc (neg_injective e)).symm
  · rintro ⟨p,rfl,rfl⟩
    exact action law p

#print axioms action
#print axioms exact_kernel
#print axioms characterize
end Wedge.Tangent
