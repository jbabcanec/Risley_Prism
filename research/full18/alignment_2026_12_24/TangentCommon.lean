import TangentTransfer
import TangentClock
import TangentFaces

/-! Obtain the same three weights on the phase and speed
differentials of the second scanner from the full measured field. -/
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}

theorem on_push (b : Frame ψ) (v : Fin 3 → K) (f : Fin 3 → Fin 18) (x : K) :
    (weighted b.D (push K f v)).D x = ∑ i, (b.D (f i)).D x * v i := by
  simp only [weighted,push,LinearMap.coe_mk,AddHom.coe_mk,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  simp [Pi.single_apply]

structure Common (b : Frame ψ) (c : Frame χ) (j : Fin 3) (p : Fin 3 → K) : Prop where
  P : Matches χ (b.D (NativeRank.phase j)) (weighted c.D (push K NativeRank.phase p))
  Q : Matches χ (b.D (speed j)) (weighted c.D (push K speed p))

theorem common (h : Specialization.Faithful χ) (e : Together ψ χ)
    (b : Frame ψ) (c : Frame χ) (j : Fin 3) : ∃ p, Common b c j p := by
  obtain ⟨a,ha,u⟩ := transport h e b c (speed j)
  obtain ⟨d,hd,v⟩ := transport h e b c (NativeRank.phase j)
  obtain ⟨p,rfl,rfl⟩ := match_columns (j:=j) (ψ:=ψ) h ha hd
  exact ⟨p,v,u⟩

theorem face_alg (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    IsAlgebraic (hardware ψ) (faceVar ψ k i).1 ∧
    IsAlgebraic (hardware ψ) (faceVar ψ k i).2 := by
  fin_cases i
  · exact ⟨cellAlg ψ (k,.first,.ux),cellAlg ψ (k,.first,.uy)⟩
  · exact ⟨cellAlg ψ (k,.second,.ux),cellAlg ψ (k,.second,.uy)⟩
  · exact ⟨cellAlg ψ (k,.third,.ux),cellAlg ψ (k,.third,.uy)⟩

theorem rotor_alg (ψ : ChartMap K) (k : Fin 17) (i : Fin 3) :
    IsAlgebraic (hardware ψ) (rotor ψ k i) := by
  obtain ⟨a,b⟩ := face_alg ψ k i
  have z : IsAlgebraic (hardware ψ) (imag K) :=
    IsAlgebraic.tower_top (hardware ψ) (isAlgebraic_algebraMap Complex.I)
  exact a.add (z.mul b)

variable {b : Frame ψ} {c : Frame χ} {j : Fin 3} {p : Fin 3 → K}

theorem Common.rotate (m : Common b c j p) (k : Fin 17) (i : Fin 3) :
    (b.D (NativeRank.phase j)).D (rotor χ k i) = imag K * rotor χ k i * p i := by
  rw [m.P _ (rotor_alg _ _ _),on_push]
  simp [c.rotate]

theorem Common.fixed (m : Common b c j p) {z : K} (a : IsAlgebraic (hardware χ) z)
    (fix : ∀ i, (c.D (NativeRank.phase i)).D z = 0) :
    (b.D (NativeRank.phase j)).D z = 0 := by
  rw [m.P z a,on_push]
  simp only [fix,zero_mul,Finset.sum_const_zero]

#print axioms common
#print axioms rotor_alg
#print axioms Common.rotate
#print axioms Common.fixed
end Wedge.Tangent
