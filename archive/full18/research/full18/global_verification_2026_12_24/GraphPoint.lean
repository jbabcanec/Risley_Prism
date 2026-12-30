import WitnessTheorem
import Mathlib.RingTheory.AlgebraicIndependent.AlgebraicClosure
import Mathlib.RingTheory.Localization.FractionRing

/-! A generic evaluation of all functions on the admissible chart.
Only the physical polynomial subring must be evaluated faithfully. -/
noncomputable section
namespace Wedge.Graph
open Wedge.AnalyticOptics Wedge.Witness Wedge.NativeRank
open MvPolynomial

abbrev ChartPt := {x : Record.Parameters // x ∈ allowed}

def coord (i : Slot) (x : ChartPt) : ℂ := physicalGraph x.val i

variable {K : Type} [Field K] [Algebra ℂ K]

def Faithful (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) :=
  ∀ p : MvPolynomial Slot ℂ,
    aeval (fun i => ψ (coord i)) p = 0 ↔ p ∈ relations physicalGraph

theorem pointEval (p : MvPolynomial Slot ℂ) (x : ChartPt) :
    aeval coord p x = eval (physicalGraph x.val) p := by
  induction p using MvPolynomial.induction_on with
  | C a => simp [Pi.algebraMap_apply]
  | add p q hp hq => simp only [map_add, Pi.add_apply, hp, hq]
  | mul_X p i h => simp only [map_mul, Pi.mul_apply, aeval_X, eval_X, h, coord]

theorem fieldEval (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (p : MvPolynomial Slot ℂ) :
    aeval (fun i => ψ (coord i)) p = ψ (aeval coord p) := by
  induction p using MvPolynomial.induction_on with
  | C a => simp
  | add p q hp hq => simp only [map_add, hp, hq]
  | mul_X p i h => simp only [map_mul, aeval_X, h]

/-- Any prime avoiding the nonzero graph polynomials provides a field
of evaluation. Existence uses primeness on the physical chart. -/
theorem genericPoint :
    ∃ (K : Type) (_ : Field K) (_ : Algebra ℂ K) (ψ : (ChartPt → ℂ) →ₐ[ℂ] K),
      Faithful ψ := by
  let J := relations physicalGraph
  have hJ : J.IsPrime := graph_prime
  let S := J.primeCompl.map (aeval coord).toRingHom.toMonoidHom
  have hd : Disjoint (↑(⊥ : Ideal (ChartPt → ℂ)) : Set (ChartPt → ℂ)) (↑S) := by
    apply Set.disjoint_left.mpr
    intro y hy hs
    obtain ⟨p,hp,rfl⟩ := Submonoid.mem_map.mp hs
    have hz : aeval coord p = 0 := (Ideal.mem_bot.mp hy)
    apply hp
    intro x hx
    exact (pointEval p ⟨x,hx⟩).symm.trans (congrFun hz ⟨x,hx⟩)
  obtain ⟨P,hP,_,dis⟩ := Ideal.exists_le_prime_disjoint ⊥ S hd
  let B := (ChartPt → ℂ) ⧸ P
  let E := FractionRing B
  let ψ : (ChartPt → ℂ) →ₐ[ℂ] E :=
    (IsScalarTower.toAlgHom ℂ B E).comp (Ideal.Quotient.mkₐ ℂ P)
  refine ⟨E,inferInstance,inferInstance,ψ,?_⟩
  intro p
  rw [fieldEval]
  constructor
  · intro h
    have eq : Ideal.Quotient.mk P (aeval coord p) = 0 :=
      (IsFractionRing.injective B E) (h.trans (map_zero _).symm)
    by_contra hp
    apply Set.disjoint_left.mp dis (Ideal.Quotient.eq_zero_iff_mem.mp eq)
    exact Submonoid.mem_map.mpr ⟨p,hp,rfl⟩
  · intro h
    have hz : aeval coord p = 0 := by
      funext x
      exact (pointEval p x).trans (h x.val x.property)
    rw [hz,map_zero]

def first (i : Fin 18) : Slot := .spot (Fin.castLE (by decide : 18 ≤ 34) i)

def measured (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (i : Fin 18) := ψ (coord (first i))

theorem measuredIndependent {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Faithful ψ) :
    AlgebraicIndependent ℂ (measured ψ) := by
  let : Algebra ℝ K := (algebraMap ℂ K).comp (algebraMap ℝ ℂ) |>.toAlgebra
  have : IsScalarTower ℝ ℂ K := IsScalarTower.of_algebraMap_eq' rfl
  apply (Algebra.IsAlgebraic.algebraicIndependent_iff ℝ ℂ).mp
  refine algebraicIndependent_iff.mpr ?_
  intro p hp
  let q := MvPolynomial.map (algebraMap ℝ ℂ) p
  have hz : rename first q ∈ relations physicalGraph := by
    apply (h _).mp
    rw [aeval_rename, aeval_map_algebraMap]
    exact hp
  obtain ⟨z,hz0,_⟩ := nine_interior
  apply nine_independent p hz0
  apply (allowed_open.eventually_mem hz0).mono
  intro x hx
  have ev : eval (physicalGraph x) (rename first q) = 0 := hz x hx
  rw [eval_rename] at ev
  change eval (⇑(algebraMap ℝ ℂ) ∘ nine x) q = 0 at ev
  rw [← aeval_eq_eval, aeval_map_algebraMap, aeval_algebraMap_apply, aeval_eq_eval] at ev
  exact (algebraMap ℝ ℂ).injective (ev.trans (map_zero _).symm)

#print axioms genericPoint
#print axioms measuredIndependent
end Wedge.Graph
end

