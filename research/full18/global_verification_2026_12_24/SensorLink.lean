import GraphTick
import SpecNative
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases

/-! Matching the optical-descent coordinate table to the native scan.
The entry position uses the six millimetre launch flight. Both angular
measurements are actual samples. The glass index is recovered by squaring
the corresponding real transmitted axial component. -/
noncomputable section
namespace Wedge.SensorLink
open Wedge.Specialization Wedge.Identification Wedge.Readout Wedge.Readout.RealClock
open Wedge.Witness Wedge.Graph Wedge.AnalyticOptics Wedge.OpticalDescent Wedge.Angular
open Wedge.Terminal
set_option maxHeartbeats 1500000
set_option maxRecDepth 3000

variable {K : Type} [Field K] [Algebra ℂ K]

theorem launch (x : Params) :
    (scanner.beam x).s = Record.slope (Record.unpack x) := by
  let b := Record.slope (Record.unpack x)
  let L := Record.lengthSq (Record.unpack x)
  let H := Real.sqrt L
  have hl : 0 < L := Record.lengthPos _
  have hp : 0 < H := Real.sqrt_pos.mpr hl
  have hs : H * H = L := by rw [← pow_two]; exact Real.sq_sqrt hl.le
  have eq : 1 - dot (inside b H) (inside b H) = 1 / L := by
    change 1 - (b.1 / H * (b.1 / H) + b.2 / H * (b.2 / H)) = 1 / L
    rw [div_mul_div_comm,div_mul_div_comm,hs,← add_div]
    have h : L = 1 + (b.1*b.1 + b.2*b.2) := rfl
    field_simp
    linarith only [h]
  change over (inside b H) (Real.sqrt (1 - dot (inside b H) (inside b H))) = b
  rw [eq,Real.sqrt_div (by norm_num : (0:ℝ) ≤ 1),Real.sqrt_one]
  change over (inside b H) (1/H) = b
  apply Prod.ext <;> simp only [over,inside] <;> field_simp

theorem entry_eq (x : Params) :
    entry (scanner.native x) (scanner.beam x) = Record.entry (Record.unpack x) := by
  unfold entry
  rw [launch]
  rfl

theorem first_face (b : Record.Rotor) :
    Record.face b (Record.clock20 17 0) = face december b := by
  simp [Record.face,Record.clock20,Record.angle,face,december,circle,times]

theorem next_face (b : Record.Rotor) :
    Record.face b (Record.clock20 17 1) = nextFace december b := by
  change times (Real.tan b.wedge) (circle (Record.angle b (Record.clock20 17 1))) =
    turn (clock b.speed) (times (Real.tan b.wedge) (circle b.phase))
  rw [clockAdvance]
  have e : Record.angle b (Record.clock20 17 1) = b.phase + stepAngle b.speed := by
    simp [Record.angle,Record.clock20,stepAngle]
    ring
  rw [e]

theorem glass (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (s : ChartPt → StageInput)
    (strict : ∀ t, (s t).Strict) :
    indexSq (evalStage ψ s) = realEval ψ (fun t => (s t).n * (s t).n) := by
  let f := realEval ψ
  let h : ChartPt → ℝ := fun t => (s t).H
  let x : ChartPt → ℝ := fun t => (s t).q.1
  let y : ChartPt → ℝ := fun t => (s t).q.2
  change f h * f h + (f x * f x + f y * f y) = f _
  rw [← map_mul, ← map_mul, ← map_mul, ← map_add, ← map_add]
  apply congrArg f
  funext t
  change (s t).H * (s t).H + dot (s t).q (s t).q = _
  rw [StageInput.Hsquare _ (strict t), sub_add_cancel]

theorem value_link (ψ : (ChartPt → ℂ) →ₐ[ℂ] K) (j : Coordinate) :
    value (tickK ψ (slot j).1) (slot j).2 = image ψ (invariant december scanner) j := by
  have strict (t : ChartPt) : (snap 0 t).Strict := t.property.1.strict 0
  change _ = realEval ψ (fun t => Wedge.Identification.read december scanner t.val j)
  cases j with
  | first i b =>
    simp only [Wedge.Identification.read,show scanner.native = Record.unpack from rfl,← first_face]
    fin_cases i <;> cases b <;> rfl
  | following i b =>
    simp only [Wedge.Identification.read,show scanner.native = Record.unpack from rfl,← next_face]
    fin_cases i <;> cases b <;> rfl
  | index i =>
    fin_cases i
    · exact glass ψ (fun t => (snap 0 t).one) (fun t => (strict t).v₁)
    · exact glass ψ (fun t => (snap 0 t).two) (fun t => (strict t).v₂)
    · exact glass ψ (fun t => (snap 0 t).three) (fun t => (strict t).v₃)
  | point b =>
    simp only [Wedge.Identification.read,entry_eq]
    cases b <;> rfl
  | slope b =>
    cases b <;> simp only [slot,value,tickK,evalSlope] <;> rfl
  | gap => rfl
  | distance => rfl

#print axioms launch
#print axioms entry_eq
#print axioms first_face
#print axioms next_face
#print axioms glass
#print axioms value_link
end Wedge.SensorLink

