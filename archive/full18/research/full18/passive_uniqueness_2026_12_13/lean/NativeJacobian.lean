import WitnessClock
import WitnessFactors
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add

noncomputable section
open Filter Topology Matrix
namespace Wedge.NativeRank
open Wedge.AnalyticOptics Wedge.Witness

/-! The 34 scalar readouts and the 18 native coordinates of the finite
three-prism chart. All derivatives are Fréchet derivatives on the given
open physical chart or ordinary derivatives of parameter curves. -/
set_option maxHeartbeats 1200000
set_option maxRecDepth 4000

def output (i : Fin 34) (x : Record.Parameters) : ℝ :=
  let p := (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).screen
  if axis i.val then p.2 else p.1

def jacobian (x : Record.Parameters) : Native :=
  Matrix.of fun i j => fderiv ℝ (output i) x (Pi.single j 1)

def Realizes (t : ℝ) (j : ℕ) (p : ℝ → Record.Parameters) : Prop :=
  ∀ k : Fin 17, ∀ᶠ s in 𝓝 (0:ℝ),
    Record.snapshot (Record.unpack (p s)) (WitnessClock.tick k.val) =
      (family k.val j).scanner (t,s)

variable {x : Record.Parameters} {p : ℝ → Record.Parameters} {j : ℕ} {t : ℝ}

theorem output_diff (hx : x ∈ Record.domain (Record.clock20 17)) (i : Fin 34) :
    DifferentiableAt ℝ (output i) x := by
  have h := Record.snapshotAnalytic (Record.unpackAnalytic x) hx.chart (WitnessClock.tick (i.val/2))
  have strict : (Record.snapshot (Record.unpack x) (WitnessClock.tick (i.val/2))).Strict :=
    hx.strict ⟨i.val/2,by omega⟩
  have a := (Scanner.screenAnalytic h strict).differentiableAt
  by_cases e : axis i.val = true
  · have e1 : output i = fun y => (Record.snapshot (Record.unpack y) (WitnessClock.tick (i.val/2))).screen.2 := by
      funext y
      simp only [output,e,if_true]
    rw [e1]
    exact a.snd
  · have e1 : output i = fun y => (Record.snapshot (Record.unpack y) (WitnessClock.tick (i.val/2))).screen.1 := by
      funext y
      simp only [output,if_neg e]
    rw [e1]
    exact a.fst

theorem jacobian_apply (x v : Record.Parameters) (i : Fin 34) :
    (jacobian x *ᵥ v) i = fderiv ℝ (output i) x v := by
  let f := fderiv ℝ (output i) x
  have sum : (∑ j : Fin 18, v j • (Pi.single j 1 : Record.Parameters)) = v := by
    funext k
    simp [Finset.sum_apply,Pi.single_apply]
  calc
    _ = ∑ j : Fin 18, f (v j • Pi.single j 1) := by
      simp only [Matrix.mulVec,dotProduct,jacobian,of_apply,map_smul,smul_eq_mul,f,mul_comm]
    _ = f v := by rw [← map_sum,sum]

/-- Each measured derivative is the action of the native Jacobian on
the path velocity divided by the same t² used in the minor. -/
theorem path_direction (hx : x ∈ Record.domain (Record.clock20 17)) (start : p 0=x)
    {v : Record.Parameters} (dp : HasDerivAt p v 0) (realize : Realizes t j p) :
    direction t j = (t^2)⁻¹ • (jacobian x *ᵥ v) := by
  funext i
  have d : HasDerivAt (fun s => output i (p s)) (fderiv ℝ (output i) x v) 0 :=
    (output_diff hx i).hasFDerivAt.comp_hasDerivAt_of_eq 0 dp start.symm
  have event : (family (i.val/2) j).trace (axis i.val) t =ᶠ[𝓝 (0:ℝ)]
      fun s => output i (p s) := by
    filter_upwards [realize ⟨i.val/2,by omega⟩] with s h
    change Record.snapshot (Record.unpack (p s)) (WitnessClock.tick (i.val/2)) =
      (family (i.val/2) j).scanner (t,s) at h
    simp only [output,Wedge.GermJet.Column.trace,h]
  have val := (d.congr_of_eventuallyEq event).deriv
  rw [direction,val,Pi.smul_apply,smul_eq_mul,jacobian_apply,div_eq_mul_inv,mul_comm]

theorem path_range (hx : x ∈ Record.domain (Record.clock20 17)) (start : p 0=x)
    (dp : DifferentiableAt ℝ p 0) (realize : Realizes t j p) :
    direction t j ∈ Set.range (jacobian x).mulVec := by
  refine ⟨(t^2)⁻¹ • deriv p 0,?_⟩
  rw [mulVec_smul]
  exact (path_direction hx start dp.hasDerivAt realize).symm

theorem phase_column (j : Fin 3) (hx : x ∈ Record.domain (Record.clock20 17))
    (start : p 0=x) (dp : HasDerivAt p (t • Pi.single (phase j) 1) 0)
    (realize : Realizes t (j.val+7) p) :
    ∃ a : ℝ, direction t (j.val+7) = a • (jacobian x).col (phase j) := by
  refine ⟨(t^2)⁻¹*t,?_⟩
  rw [path_direction hx start dp realize,mulVec_smul,mulVec_single_one,smul_smul]

private def vary (x : Record.Parameters) (j : Fin 18) (s : ℝ) : Record.Parameters :=
  x + s • Pi.single j 1

private theorem basis_rate (hx : x ∈ Record.domain (Record.clock20 17))
    (i : Fin 34) (j : Fin 18) :
    deriv (fun s => output i (vary x j s)) 0 = jacobian x i j := by
  have path : HasDerivAt (vary x j) (Pi.single j 1) 0 := by
    have r := ((hasDerivAt_id' (0:ℝ)).smul_const (Pi.single j (1:ℝ) : Record.Parameters)).const_add x
    rw [one_smul] at r
    exact r
  have at0 : x=vary x j 0 := by simp [vary]
  exact ((output_diff hx i).hasFDerivAt.comp_hasDerivAt_of_eq 0 path at0).deriv

private theorem varySpeed (x : Record.Parameters) (i : Fin 3) (s : ℝ) :
    Record.unpack (vary x (speed i) s)=WitnessClock.shifted (Record.unpack x) i s 0 := by
  have off : ∀ i : Fin 3, (12:Fin 18) ≠ speed i ∧ (13:Fin 18) ≠ speed i ∧
      (14:Fin 18) ≠ speed i ∧ (15:Fin 18) ≠ speed i ∧
      (16:Fin 18) ≠ speed i ∧ (17:Fin 18) ≠ speed i := by decide
  have slots : ∀ i j : Fin 3,
      let k := Fin.castLE (by decide : 3 ≤ 18) j
      (k=speed i ↔ j=i) ∧ k+3 ≠ speed i ∧ k+6 ≠ speed i ∧ k+9 ≠ speed i := by decide
  obtain ⟨o1,o2,o3,o4,o5,o6⟩ := off i
  simp only [Record.unpack,WitnessClock.shifted,Wedge.Readout.Native.mk.injEq]
  refine ⟨?_,?_⟩
  · funext j
    obtain ⟨a,b,c,d⟩ := slots i j
    simp [vary,Pi.single_apply,a,b,c,d,mul_ite]
  · simp [vary,o1,o2,o3,o4,o5,o6]

private theorem varyPhase (x : Record.Parameters) (i : Fin 3) (s : ℝ) :
    Record.unpack (vary x (phase i) s)=WitnessClock.shifted (Record.unpack x) i 0 s := by
  have off : ∀ i : Fin 3, (12:Fin 18) ≠ phase i ∧ (13:Fin 18) ≠ phase i ∧
      (14:Fin 18) ≠ phase i ∧ (15:Fin 18) ≠ phase i ∧
      (16:Fin 18) ≠ phase i ∧ (17:Fin 18) ≠ phase i := by decide
  have slots : ∀ i j : Fin 3,
      let k := Fin.castLE (by decide : 3 ≤ 18) j
      k ≠ phase i ∧ k+3 ≠ phase i ∧ (k+6=phase i ↔ j=i) ∧ k+9 ≠ phase i := by decide
  obtain ⟨o1,o2,o3,o4,o5,o6⟩ := off i
  simp only [Record.unpack,WitnessClock.shifted,Wedge.Readout.Native.mk.injEq]
  refine ⟨?_,?_⟩
  · funext j
    obtain ⟨a,b,c,d⟩ := slots i j
    simp [vary,Pi.single_apply,a,b,c,d,mul_ite]
  · simp [vary,o1,o2,o3,o4,o5,o6]

/-- True speed columns in turns per second, phase columns in radians. -/
theorem clock_law (hx : x ∈ Record.domain (Record.clock20 17)) :
    ClockLaw (jacobian x) ticks (2*Real.pi/20) := by
  intro i j
  have eq : (fun s => output i (vary x (speed j) s)) =
      fun s => output i (vary x (phase j) (WitnessClock.factor (i.val/2)*s)) := by
    funext s
    simp only [output,varySpeed,varyPhase,WitnessClock.tickIdentity]
  have d := deriv_comp_mul_left (WitnessClock.factor (i.val/2))
    (fun s => output i (vary x (phase j) s)) 0
  rw [mul_zero,basis_rate hx i (phase j),smul_eq_mul] at d
  rw [← basis_rate hx i (speed j),eq,d,ticks_apply,WitnessClock.factor]
  ring

#print axioms output_diff
#print axioms jacobian_apply
#print axioms path_direction
#print axioms path_range
#print axioms phase_column
#print axioms clock_law
end Wedge.NativeRank
