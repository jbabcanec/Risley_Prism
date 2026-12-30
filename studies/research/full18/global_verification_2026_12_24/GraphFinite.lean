import GraphPoint
import GraphClock
import GraphExchange

/-! The graph field is finite over the observation field at its generic
point. This does not yet prove it has degree one. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Witness Wedge.NativeRank IntermediateField
variable {K : Type} [Field K] [Algebra ℂ K]

def realEval (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) : (ChartPt → ℝ) →+* K where
  toFun f := ψ (fun t => (f t : ℂ))
  map_zero' := by simp only [Pi.zero_apply,Complex.ofReal_zero]; exact ψ.map_zero
  map_one' := by simp only [Pi.one_apply,Complex.ofReal_one]; exact ψ.map_one
  map_add' := by
    intro f g
    simp only [Pi.add_apply,Complex.ofReal_add]
    exact ψ.map_add _ _
  map_mul' := by
    intro f g
    simp only [Pi.mul_apply,Complex.ofReal_mul]
    exact ψ.map_mul _ _

def seed (i : Fin 18) : Slot :=
  if h : i.val < 11 then .turn ⟨i.val,h⟩ true else .linear ⟨i.val - 11,by omega⟩

def raw (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 18) := ψ (coord (seed i))

def hardware (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) :=
  adjoin ℂ (Set.range (raw ψ))

def observations (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) :=
  adjoin ℂ (Set.range fun i : Fin 34 => ψ (coord (.spot i)))

theorem seedAlg (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 18) :
    IsAlgebraic (hardware ψ) (raw ψ i) :=
  isAlgebraic_algebraMap (A:=K)
    (⟨raw ψ i,subset_adjoin ℂ _ (Set.mem_range_self i)⟩ : hardware ψ)

theorem turns (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 11) :
    Trig (hardware ψ) (realEval ψ) (fun t => turnAngle i t.val) := by
  apply trig
  let j : Fin 18 := ⟨i.val,by omega⟩
  have h := seedAlg ψ j
  have e : seed j = .turn i true := dif_pos i.isLt
  unfold raw at h
  rw [e] at h
  exact h

theorem linear (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 7) :
    A (hardware ψ) (realEval ψ) (fun t => t.val (linearIndex i)) := by
  let j : Fin 18 := ⟨i.val + 11,by omega⟩
  have h := seedAlg ψ j
  have e : seed j = .linear i := by
    simp only [seed,j,dif_neg (by omega : ¬ i.val + 11 < 11)]
    congr 1
  unfold raw at h
  rw [e] at h
  exact h

theorem angleAt (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 11) (hi : 3 ≤ i.val) :
    Trig (hardware ψ) (realEval ψ) (fun t => t.val (turnIndex i)) := by
  simpa only [turnAngle,if_neg (not_lt.mpr hi),one_mul] using turns ψ i

set_option maxHeartbeats 1500000 in
theorem screenAt (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (k : ℕ) :
    V (hardware ψ) (realEval ψ)
      (fun t => (Record.snapshot (Record.unpack t.val) (k/20)).screen) := by
  apply clockScreen (x:=fun t : ChartPt => Record.unpack t.val)
  · intro b
    change IsAlgebraic (hardware ψ) (ψ (algebraMap ℂ (ChartPt → ℂ) (b : ℂ)))
    rw [ψ.commutes]
    exact IsAlgebraic.tower_top (hardware ψ) (isAlgebraic_algebraMap (b : ℂ))
  · intro i
    fin_cases i
    · exact angleAt ψ 3 (by decide)
    · exact angleAt ψ 4 (by decide)
    · exact angleAt ψ 5 (by decide)
  · intro i
    fin_cases i
    · exact angleAt ψ 6 (by decide)
    · exact angleAt ψ 7 (by decide)
    · exact angleAt ψ 8 (by decide)
  · intro i
    fin_cases i
    · exact turns ψ 0
    · exact turns ψ 1
    · exact turns ψ 2
  · intro i
    fin_cases i
    · exact linear ψ 0
    · exact linear ψ 1
    · exact linear ψ 2
  · exact linear ψ 3
  · exact linear ψ 4
  · exact angleAt ψ 9 (by decide)
  · exact angleAt ψ 10 (by decide)
  · exact ⟨linear ψ 5,linear ψ 6⟩

theorem graphAlg (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Slot) :
    IsAlgebraic (hardware ψ) (ψ (coord i)) := by
  cases i with
  | turn j b =>
    cases b
    · exact (turns ψ j).2
    · exact (turns ψ j).1
  | linear j => exact linear ψ j
  | spot j =>
    have a := screenAt ψ (j.val/2)
    change A (hardware ψ) (realEval ψ) (fun t => output j t.val)
    unfold output
    dsimp only
    split
    · exact a.2
    · exact a.1

theorem overNine {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) (i : Slot) :
    IsAlgebraic (adjoin ℂ (Set.range (measured ψ))) (ψ (coord i)) :=
  exchange (r:=raw ψ) (measuredIndependent h) (fun j => graphAlg ψ (first j)) (graphAlg ψ i)

theorem overSeventeen {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) (i : Slot) :
    IsAlgebraic (observations ψ) (ψ (coord i)) := by
  apply IntermediateField.isAlgebraic_adjoin_iff.mpr
  apply IsAlgebraic.tower_top_of_subalgebra_le _ (IntermediateField.isAlgebraic_adjoin_iff.mp (overNine h i))
  apply Algebra.adjoin_mono
  rintro _ ⟨j,rfl⟩
  exact ⟨Fin.castLE (by decide : 18 ≤ 34) j,rfl⟩

def fullField (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) :=
  adjoin (observations ψ) (Set.range fun i : Slot => ψ (coord i))

theorem finiteGraph {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) :
    FiniteDimensional (observations ψ) (fullField ψ) := by
  have : Finite Slot := by
    let f : ((Fin 11 × Bool) ⊕ Fin 7 ⊕ Fin 34) → Slot :=
      Sum.elim (fun b => .turn b.1 b.2) (Sum.elim Slot.linear Slot.spot)
    apply Finite.of_surjective f
    intro x
    cases x with
    | turn i b => exact ⟨.inl (i,b),rfl⟩
    | linear i => exact ⟨.inr (.inl i),rfl⟩
    | spot i => exact ⟨.inr (.inr i),rfl⟩
  apply IntermediateField.finiteDimensional_adjoin
  rintro _ ⟨i,rfl⟩
  exact (overSeventeen h i).isIntegral


theorem generation (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) :
    (fullField ψ).restrictScalars ℂ =
      adjoin ℂ (Set.range fun i : Slot => ψ (coord i)) := by
  unfold fullField
  rw [restrictScalars_adjoin_eq_sup]
  apply sup_eq_right.mpr
  apply adjoin_le_iff.mpr
  rintro _ ⟨i,rfl⟩
  exact subset_adjoin ℂ _ ⟨.spot i,rfl⟩

/-- The concrete graph field exists and is finite over the subfield generated by
the 34 observations. No assumption about a field of competing explanations. -/
theorem finiteGraphExists :
    ∃ (K : Type) (_ : Field K) (_ : Algebra ℂ K) (ψ : (ChartPt → ℂ) →ₐ[ℂ] K),
      Faithful ψ ∧ FiniteDimensional (observations ψ) (fullField ψ) := by
  obtain ⟨E,f,a,ψ,h⟩ := genericPoint
  exact ⟨E,f,a,ψ,h,finiteGraph h⟩

#print axioms generation
#print axioms finiteGraphExists
#print axioms graphAlg
#print axioms overNine
#print axioms overSeventeen
#print axioms finiteGraph
end Wedge.Graph
end
