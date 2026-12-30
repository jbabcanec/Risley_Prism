import WitnessDirections
import NativeRank

/-! Factor the two measured square matrices through the native Jacobian.
Only statements about the ranges of the unweighted directions and the
three clock-weighted phase directions are needed for the lower bounds.
-/
open Matrix Filter Topology
noncomputable section
namespace Wedge.NativeRank
open Wedge.Witness

abbrev Lifted (J : Native) := fromCols J (ticks*J)

def Directions (t : ℝ) (J : Native) : Prop :=
  ∀ j : ℕ, j < 15 → direction t j ∈ Set.range J.mulVec

def Phases (t : ℝ) (J : Native) : Prop :=
  ∀ j : ℕ, j < 3 → clock (direction t (j+7)) ∈ Set.range J.mulVec

private theorem factorColumns {ι : Type} [Fintype ι] {n : ℕ} (hn : n ≤ 34)
    (M : Matrix (Fin n) (Fin n) ℝ) (A : Matrix (Fin 34) ι ℝ)
    (column : ∀ j, ∃ x : ι → ℝ, ∀ i, M i j = (A *ᵥ x) (Fin.castLE hn i)) :
    ∃ C : Matrix ι (Fin n) ℝ, M = firstRows n * A * C := by
  let C : Matrix ι (Fin n) ℝ := Matrix.of fun k j => Classical.choose (column j) k
  refine ⟨C,?_⟩
  rw [Matrix.mul_assoc]
  ext i j
  rw [firstRows_apply hn]
  exact Classical.choose_spec (column j) i

theorem factor18 {t : ℝ} {J : Native} (u : Directions t J) (p : Phases t J) :
    ∃ C : Matrix (Fin 18) (Fin 18) ℝ, measured 18 t = firstRows 18 * J * C := by
  apply factorColumns (by decide)
  intro j
  by_cases h : j.val < 15
  · obtain ⟨x,hx⟩ := u j h
    refine ⟨x,?_⟩
    intro i
    rw [entry_dir t 18 i j (by decide),hx]
    simp [source,weight,indexU,h,not_le.mpr h]
  · have hi : j.val-15 < 3 := by omega
    have a : j.val+7-15=j.val-15+7 := by omega
    obtain ⟨x,hx⟩ := p _ hi
    refine ⟨x,?_⟩
    intro i
    rw [entry_dir t 18 i j (by decide),hx]
    simp [source,weight,indexU,show 15 ≤ j.val by omega,
      show ¬ j.val+7<15 by omega,show j.val+7<30 by omega,a,clock]

private theorem firstBlock {J : Native} {v : Fin 34 → ℝ} (h : v ∈ Set.range J.mulVec) :
    v ∈ Set.range (Lifted J).mulVec := by
  obtain ⟨x,hx⟩ := h
  refine ⟨Sum.elim x 0,?_⟩
  rw [Lifted,fromCols_mulVec_sumElim,mulVec_zero,add_zero,hx]

private theorem secondBlock {J : Native} {v : Fin 34 → ℝ} (h : v ∈ Set.range J.mulVec) :
    clock v ∈ Set.range (Lifted J).mulVec := by
  obtain ⟨x,hx⟩ := h
  refine ⟨Sum.elim 0 x,?_⟩
  rw [Lifted,fromCols_mulVec_sumElim,mulVec_zero,zero_add,← mulVec_mulVec,hx]
  funext i
  exact mulVec_diagonal _ _ _

theorem factor33 {t : ℝ} {J : Native} (u : Directions t J) (p : Phases t J) :
    ∃ C : Matrix Pair (Fin 33) ℝ, measured 33 t = firstRows 33 * Lifted J * C := by
  apply factorColumns (by decide)
  intro j
  by_cases h : j.val < 15
  · obtain ⟨x,hx⟩ := firstBlock (u j h)
    refine ⟨x,?_⟩
    intro i
    rw [entry_dir t 33 i j (by decide),hx]
    simp [source,weight,indexU,h]
  by_cases g : j.val < 30
  · obtain ⟨x,hx⟩ := secondBlock (u (j.val-15) (by omega))
    refine ⟨x,?_⟩
    intro i
    rw [entry_dir t 33 i j (by decide),hx]
    simp [source,weight,indexU,h,g,clock]
  · obtain ⟨x,hx⟩ := secondBlock (p (j.val-30) (by omega))
    refine ⟨x,?_⟩
    intro i
    rw [entry_dir t 33 i j (by decide),hx]
    simp [source,weight,indexU,h,g,clock,mul_assoc]

/-- It suffices to identify the three phase directions as multiples
of the actual phase columns. The clock sends them to speed columns. -/
theorem phase_range {t c : ℝ} {J : Native} (law : ClockLaw J ticks c) (nc : c ≠ 0)
    (phaseCol : ∀ j : Fin 3, ∃ a : ℝ, direction t (j.val+7) = a • J.col (phase j)) :
    Phases t J := by
  intro j hj
  obtain ⟨a,ha⟩ := phaseCol ⟨j,hj⟩
  refine ⟨(a/c) • Pi.single (speed ⟨j,hj⟩) 1,?_⟩
  rw [mulVec_smul,mulVec_single_one,ha]
  funext i
  rw [Pi.smul_apply,smul_eq_mul,col_apply,law,ticks_apply,clock,Pi.smul_apply,
    smul_eq_mul,col_apply,← mul_assoc,div_mul_cancel₀ a nc]
  ring

/-- Actual injective minors give both native ranks. -/
theorem witness_ranks {t c : ℝ} {J : Native} (law : ClockLaw J ticks c)
    (u : Directions t J) (p : Phases t J)
    (inj33 : Function.Injective (measured 33 t).mulVec)
    (inj18 : Function.Injective (measured 18 t).mulVec) :
    J.rank=18 ∧ (Lifted J).rank=33 := by
  obtain ⟨C18,h18⟩ := factor18 u p
  obtain ⟨C33,h33⟩ := factor33 u p
  exact native_rank law _ C18 _ C33 inj18 inj33 h18 h33

/-- Eventual validity is inherited from the proved positive-root
measured limits. The remaining input concerns the native change of
variables at the common witness and its clock identity. -/
theorem eventual_ranks (J : ℝ → Native) (c : ℝ)
    (native : ∀ᶠ t in 𝓝[>] (0:ℝ), ClockLaw (J t) ticks c ∧ Directions t (J t) ∧ Phases t (J t)) :
    ∀ᶠ t in 𝓝[>] (0:ℝ), (J t).rank=18 ∧ (Lifted (J t)).rank=33 := by
  filter_upwards [native,both_real] with t h m
  exact witness_ranks h.1 h.2.1 h.2.2 m.1 m.2

#print axioms factor18
#print axioms factor33
#print axioms phase_range
#print axioms witness_ranks
#print axioms eventual_ranks
end Wedge.NativeRank
