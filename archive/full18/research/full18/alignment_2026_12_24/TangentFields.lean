import EulerConstants
import GraphLift

/-! Linear combinations of field derivations, Lie brackets and
propagation of a vanishing differential across a separable extension. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.Flow IntermediateField
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 1800000
variable {K : Type} [Field K]

def weighted {ι : Type} [Fintype ι] (D : ι → Diff K) (v : ι → K) : Diff K where
  D x := ∑ i, (D i).D x * v i
  add x y := by
    simp only [Wedge.EulerExponents.Derivation.add,add_mul,Finset.sum_add_distrib]
  mul x y := by
    rw [Finset.sum_mul,Finset.mul_sum,← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [(D i).mul]
    ring

def scaled (v : K) (D : Diff K) : Diff K where
  D x := v * D.D x
  add x y := by rw [D.add,mul_add]
  mul x y := by rw [D.mul]; ring

def diff (P Q : Diff K) : Diff K where
  D x := P.D x - Q.D x
  add x y := by rw [P.add,Q.add]; ring
  mul x y := by rw [P.mul,Q.mul]; ring

def bracket (P Q : Diff K) : Diff K where
  D x := P.D (Q.D x) - Q.D (P.D x)
  add x y := by rw [Q.add,P.add,P.add,Q.add]; ring
  mul x y := by rw [Q.mul,P.add,P.mul,P.mul,P.mul,Q.add,Q.mul,Q.mul]; ring

variable [CharZero K]

omit [CharZero K] in
theorem fixed_alg {F : Type} [Field F] [CharZero F] [Algebra F K] (D : Diff K)
    (zero : ∀ c : F, D.D (algebraMap F K c) = 0)
    {x : K} (a : IsAlgebraic F x) : D.D x = 0 := by
  let L : K →ₗ[F] K := {
    toFun := D.D
    map_add' := D.add
    map_smul' := by
      intro c z
      change D.D (c • z) = c • D.D z
      rw [Algebra.smul_def,Algebra.smul_def,D.mul,zero,zero_mul,zero_add] }
  let d : _root_.Derivation F K K := _root_.Derivation.mk' L (by
    intro a b
    change D.D (a*b)=a*D.D b+b*D.D a
    rw [D.mul,mul_comm (D.D a),add_comm])
  have e := d.map_aeval (minpoly F x) x
  rw [minpoly.aeval,map_zero,smul_eq_mul] at e
  exact (mul_eq_zero.mp e.symm).resolve_left
    ((minpoly.irreducible a.isIntegral).separable.aeval_derivative_ne_zero (minpoly.aeval F x))

variable [Algebra ℂ K]

omit [CharZero K] in
theorem generated {ι : Type} {s : ι → K} (D : Diff K)
    (scalar : ∀ c : ℂ, D.D (algebraMap ℂ K c) = 0)
    (kill : ∀ i, D.D (s i) = 0) (z : adjoin ℂ (Set.range s)) :
    D.D (algebraMap (adjoin ℂ (Set.range s)) K z) = 0 := by
  let T : IntermediateField ℂ K :=
    { constantsOf D with algebraMap_mem' := scalar }
  have h : adjoin ℂ (Set.range s) ≤ T := adjoin_le_iff.mpr (by
    rintro _ ⟨i,rfl⟩
    exact kill i)
  exact h z.property

theorem on_cell {ψ : (ChartPt → ℂ) →ₐ[ℂ] K} (h : Graph.Faithful ψ)
    (D : Diff K) (scalar : ∀ c : ℂ, D.D (algebraMap ℂ K c) = 0)
    (kill : ∀ i, D.D (measured ψ i) = 0) (j : Cell) : D.D (cell ψ j) = 0 := by
  have z := exchange (r:=raw ψ) (measuredIndependent h)
    (fun i => graphAlg ψ (first i)) (cellAlg ψ j)
  exact fixed_alg D (generated D scalar kill) z

#print axioms weighted
#print axioms bracket
#print axioms fixed_alg
#print axioms generated
#print axioms on_cell
end Wedge.Tangent
