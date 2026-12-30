import FlowRigidity
import TenthDesign

/-! Unwrapping of an arbitrary calibrated positive sampling clock.
The reference chart is enlarged to the open interval between the two
Nyquist endpoints. The optical invariants do not change. -/
noncomputable section
namespace Wedge.Flow
open Wedge.Specialization Wedge.Witness Wedge.Cover Wedge.Graph
open Wedge.Readout Wedge.Readout.RealClock Wedge.Identification
open Wedge.AnalyticOptics Wedge.AnalyticOptics.Record Wedge.Candidates
open Wedge.Sampling Wedge.Tenth
set_option maxHeartbeats 2000000
set_option maxRecDepth 5000

def Alignment : Prop :=
  ∀ (M : Type) [Field M] [Algebra ℂ M] (ψ : (ChartPt → ℂ) →ₐ[ℂ] M),
    Specialization.Faithful ψ → AxisProblem ψ

theorem whole_clock {a b : ℝ} (ha : |a| < 10) (hb : |b| < 10)
    (same : RealClock.clock a = RealClock.clock b) : a = b := by
  have h := abs_lt.mp ha
  have k := abs_lt.mp hb
  exact clockWindow (by linarith) (by linarith) same

def wide : Chart ℝ := { december with
  speedOK := fun x => |x| < 10
  clockInj := fun ha hb => whole_clock ha hb }

theorem wide_reference (solve : Alignment) :
    ∃ q : MvPolynomial (Fin 34) ℂ,
      let V := {x ∈ allowed | atRecord (Specialization.output scanner) q x ≠ 0}
      IsOpen V ∧ allowed ⊆ closure V ∧
      ∀ a ∈ V, ∀ b ∈ domain17, indicesAtLeastOne b →
        Physical wide (scanner.native a) (scanner.beam a) →
        Admitted wide (scanner.native b) (scanner.beam b) →
        trace (clock20 17) a = trace (clock20 17) b → a = b := by
  obtain ⟨M,fm,am,ψ,faith⟩ := generic_field
  have := chartZero ψ
  have covers : Covers ψ := by
    intro f g ne k early
    obtain ⟨ax⟩ := solve M ψ faith f g ne k early
    exact from_axes ax (embedded_physical faith f k) (embedded_physical faith g k)
      (screen_fixed f g k)
  obtain ⟨q,op,den,identifyOn⟩ := specialize_optics allowed_open allowed_connected
    faith scanner wide (fun i x hx => output_analytic i x hx.1)
    (fun j x hx => invariant_analytic j x hx.1) (descent faith covers)
  refine ⟨q,op,den,?_⟩
  intro a ha b hb one pa pb same
  exact unpack_injective (identifyOn a ha b (boundary hb one)
    (fun i => (output_analytic i b hb).continuousAt.continuousWithinAt)
    (fun j => (invariant_analytic j b hb).continuousAt.continuousWithinAt)
    pa pb same).1

structure Range (s : ℝ) (x : Parameters) : Prop where
  speed : ∀ i, |((unpack x).rotor i).speed| < s/2
  tilt : ∀ i, nonnegative ((unpack x).rotor i).wedge
  phase : ∀ i, full ((unpack x).rotor i).phase
  glass : indicesAtLeastOne x

theorem wedgeScale (s : ℝ) (x : Parameters) (i : Fin 3) :
    ((unpack (Sampling.scale (20 / s) x)).rotor i).wedge = ((unpack x).rotor i).wedge := by
  have no : ¬ (Fin.castLE (by decide : 3 ≤ 18) i + 3).val < 3 := by revert i; decide
  simp only [unpack,Sampling.scale,if_neg no]

theorem wide_admission {s : ℝ} (hs : 0 < s) {x : Parameters}
    (dx : x ∈ domain (Sampling.clock s 17)) (rx : Range s x) :
    let z := Sampling.scale (20/s) x
    indicesAtLeastOne z ∧ Admitted wide (scanner.native z) (scanner.beam z) := by
  let z := Sampling.scale (20/s) x
  have d : z ∈ domain17 := (Sampling.domain_eq s x 17).mpr dx
  have idx : indicesAtLeastOne z := by
    intro i
    rw [show z = Sampling.scale (20/s) x from rfl,index_eq]
    exact rx.glass i
  refine ⟨idx,⟨?_,?_,?_,fun i => lt_of_lt_of_le zero_lt_one (idx i),
    strictBeam d,d.chart.ax,d.chart.ay,(Wedge.SensorLink.launch _).symm⟩⟩
  · intro i
    have lt : (Fin.castLE (by decide : 3 ≤ 18) i).val < 3 := i.isLt
    change |((unpack (Sampling.scale (20/s) x)).rotor i).speed| < 10
    have h : |20/s * ((unpack x).rotor i).speed| < 10 := by
      rw [abs_mul,abs_of_pos (show 0 < 20/s by positivity),div_mul_eq_mul_div,div_lt_iff₀ hs]
      linarith [rx.speed i]
    simpa only [unpack,Sampling.scale,if_pos lt] using h
  · intro i
    exact (wedgeScale s x i).symm ▸ rx.tilt i
  · intro i
    have no : ¬ (Fin.castLE (by decide : 3 ≤ 18) i + 6).val < 3 := by revert i; decide
    change full ((unpack (Sampling.scale (20/s) x)).rotor i).phase
    simpa only [unpack,Sampling.scale,if_neg no] using rx.phase i

#print axioms whole_clock
#print axioms wide_reference
#print axioms wedgeScale
#print axioms wide_admission
end Wedge.Flow
