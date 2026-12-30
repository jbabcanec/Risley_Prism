import TangentRelative
import TangentConstant
import TangentFrozen
import TangentSingle
import MixedBlock
noncomputable section
namespace Wedge.Tangent
open Wedge.Graph Wedge.NativeRank Wedge.Witness Wedge.AnalyticOptics Wedge.Terminal
open Wedge.Mixed Wedge.Angular Wedge.LastAxis Wedge.OpticalDescent
local notation "Diff" => Wedge.EulerExponents.Derivation
set_option maxHeartbeats 2000000
set_option maxRecDepth 6000
variable {K : Type} [Field K] [Algebra ℂ K] {ψ χ : ChartMap K}
open Wedge.Flow Wedge.Impact Wedge.Ordered Wedge.Spatial Wedge.Radicals

theorem physical (h : Specialization.Faithful ψ) (k : Fin 17) :
    PhysicalTick (tickK ψ k) := Wedge.Cover.embedded_physical h (liftField ψ).val k

theorem Frame.source (b : Frame ψ) (k : Fin 17) (i j : Fin 3) :
    (axis b j).D (rotor ψ k i) = if i = j then rotor ψ k i else 0 := by
  simp only [axis,scaled,b.rotate]
  split
  · rw [← mul_assoc,neg_mul,isq,neg_neg,one_mul]
  · rw [mul_zero]

theorem block [CharZero K] (b : Frame ψ) (c : Frame χ)
    (h : Specialization.Faithful ψ) (g : Specialization.Faithful χ)
    (e : Together ψ χ) (k : Fin 17) (j : Fin 3) :
    Block (axis b j) (imag K) (tickK ψ k) (tickK χ k) j := by
  obtain ⟨p,m⟩ := common g e b c j
  refine ⟨stationary_scaled (b.stationary k j) _,stationary_scaled (m.stationary k) _,
    fun i => b.source k i j,?_,?_⟩
  · intro i
    refine ⟨p i,?_,?_⟩
    · simp only [axis,scaled,m.constant g e,mul_zero]
    change -imag K * (b.D (NativeRank.phase j)).D (rotor χ k i) = p i * rotor χ k i
    rw [m.rotate,← mul_assoc,← mul_assoc,neg_mul,isq,neg_neg,one_mul,mul_comm]
  intro i
  have n : rotor ψ k j ≠ 0 := by
    apply Wedge.Cover.phase_ne isq
    have r := physical h k
    fin_cases j
    · exact r.ga.u2
    · exact r.gb.u2
    · exact r.gc.u2
  have t : Transcendental (constantsOf (axis b j)) (rotor ψ k j) := by
    intro a
    have z := fixed_alg (axis b j) (fun x : constantsOf (axis b j) => x.property) a
    rw [b.source,if_pos rfl] at z
    exact n z
  exact replace_generator (r:=raw ψ (NativeRank.phase j)) t
    (orbit_alg b j (rotor_alg ψ k j)) (rival_alg b j g e (rotor_alg χ k i))

#print axioms physical
#print axioms Frame.source
#print axioms block
end Wedge.Tangent
