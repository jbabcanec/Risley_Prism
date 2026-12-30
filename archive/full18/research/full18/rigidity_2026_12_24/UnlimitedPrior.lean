import TenthDesign

/-! Exhaust the prior with unbounded signed rotor speeds by closed
speed windows. Phases run over a single turn independently. -/
noncomputable section
namespace Wedge.Tenth
open Set Wedge.AnalyticOptics Wedge.AnalyticOptics.Record
open Wedge.Specialization Wedge.Readout.RealClock
set_option maxHeartbeats 1800000

def unrestricted : Set Parameters :=
  {x | (∀ i, nonnegative ((unpack x).rotor i).wedge) ∧
    indicesAtLeastOne x ∧ fullPhases x}

def bounded (m : ℕ) : Set Parameters :=
  {x ∈ unrestricted | ∀ i : Fin 3, |((unpack x).rotor i).speed| ≤ (m:ℝ)}

theorem locally_unrestricted : IsLocallyClosed unrestricted := by
  have a (i : Fin 3) : IsClosed {x : Parameters | nonnegative ((unpack x).rotor i).wedge} :=
    (isClosed_Icc.preimage (continuous_apply (Fin.castLE (by decide : 3 ≤ 18) i + 3)))
  have b (i : Fin 3) : IsClosed {x : Parameters | 1 ≤ ((unpack x).rotor i).glass} :=
    isClosed_le continuous_const (continuous_apply (Fin.castLE (by decide : 3 ≤ 18) i + 9))
  have c (i : Fin 18) : IsClosed {x : Parameters | phase i → 0 ≤ x i} := by
    by_cases h : phase i
    · simp only [h,true_implies]
      exact isClosed_le continuous_const (continuous_apply i)
    · simp only [h,false_implies,ofPred_true]
      exact isClosed_univ
  have d (i : Fin 18) : IsOpen {x : Parameters | phase i → x i < 2*Real.pi} := by
    by_cases h : phase i
    · simp only [h,true_implies]
      exact isOpen_lt (continuous_apply i) continuous_const
    · simp only [h,false_implies,ofPred_true]
      exact isOpen_univ
  have eq : unrestricted =
      {x : Parameters | ∀ i, nonnegative ((unpack x).rotor i).wedge} ∩
      ({x : Parameters | indicesAtLeastOne x} ∩
      ({x : Parameters | ∀ i, phase i → 0 ≤ x i} ∩
      {x : Parameters | ∀ i, phase i → x i < 2*Real.pi})) := by
    ext x
    exact ⟨fun h => ⟨h.1,h.2.1,(fun i hi => (h.2.2 i hi).1),fun i hi => (h.2.2 i hi).2⟩,
      fun h => ⟨h.1,h.2.1,fun i hi => ⟨h.2.2.1 i hi,h.2.2.2 i hi⟩⟩⟩
  rw [eq]
  simp only [indicesAtLeastOne,ofPred_forall]
  exact (isClosed_iInter a).isLocallyClosed.inter
    ((isClosed_iInter b).isLocallyClosed.inter
    (by simpa only [ofPred_forall] using
      ((isClosed_iInter c).isLocallyClosed.inter (isOpen_iInter_of_finite d).isLocallyClosed)))

theorem locally_bounded (m : ℕ) : IsLocallyClosed (bounded m) := by
  have a (i : Fin 3) : IsClosed {x : Parameters | |((unpack x).rotor i).speed| ≤ (m:ℝ)} :=
    isClosed_le (continuous_apply (Fin.castLE (by decide : 3 ≤ 18) i)).abs continuous_const
  unfold bounded
  rw [ofPred_and,ofPred_forall]
  exact locally_unrestricted.inter (isClosed_iInter a).isLocallyClosed

theorem bounded_phases (m : ℕ) : independentPhases (bounded m) := by
  refine ⟨fun _ h => h.1.2.2,?_⟩
  rintro x ⟨⟨tilt,glass,_⟩,speed⟩ y py keep
  refine ⟨⟨?_,?_,py⟩,?_⟩
  · intro i
    have no : ¬ phase (Fin.castLE (by decide : 3 ≤ 18) i + 3) := by revert i; decide
    change nonnegative (y (Fin.castLE (by decide : 3 ≤ 18) i + 3))
    rw [keep _ no]
    exact tilt i
  · intro i
    have no : ¬ phase (Fin.castLE (by decide : 3 ≤ 18) i + 9) := by revert i; decide
    change 1 ≤ y (Fin.castLE (by decide : 3 ≤ 18) i + 9)
    rw [keep _ no]
    exact glass i
  · intro i
    have no : ¬ phase (Fin.castLE (by decide : 3 ≤ 18) i) := by revert i; decide
    change |y (Fin.castLE (by decide : 3 ≤ 18) i)| ≤ (m:ℝ)
    rw [keep _ no]
    exact speed i

theorem bounded_rates (m : ℕ) : Bounds (bounded m) (6*(m:ℝ)) := by
  refine ⟨?_,fun _ h => h.1.1,?_,fun _ h => h.1.2.1⟩
  · intro x hx i
    exact (hx.2 i).trans (by linarith [Nat.cast_nonneg (α:=ℝ) m])
  · intro x hx i
    exact hx.1.2.2 (Fin.castLE (by decide : 3 ≤ 18) i + 6) (by revert i; decide)

theorem together {x y : Parameters} (hx : x ∈ unrestricted) (hy : y ∈ unrestricted) :
    ∃ m, x ∈ bounded m ∧ y ∈ bounded m := by
  obtain ⟨m,h⟩ := exists_nat_gt (max ‖x‖ ‖y‖)
  have a (z : Parameters) (hz : ‖z‖ ≤ (m:ℝ)) (i : Fin 3) :
      |((unpack z).rotor i).speed| ≤ (m:ℝ) := by
    rw [← Real.norm_eq_abs]
    exact (norm_le_pi_norm z (Fin.castLE (by decide : 3 ≤ 18) i)).trans hz
  exact ⟨m,⟨hx,a x (le_max_left _ _ |>.trans h.le)⟩,
    ⟨hy,a y (le_max_right _ _ |>.trans h.le)⟩⟩

#print axioms locally_unrestricted
#print axioms locally_bounded
#print axioms bounded_phases
#print axioms bounded_rates
#print axioms together
end Wedge.Tenth
