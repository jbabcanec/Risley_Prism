import CentralPath
open Real Filter Topology
noncomputable section
namespace Wedge.Witness
open Wedge.AnalyticOptics

/-- A common strict subrange of both physical priors, with phases
using a signed local representative near zero. The full-circle prior
identifies these representatives modulo a turn. -/
structure Interior (v : Record.Native) : Prop where
  speeds : ∀ i, -(7/2) < (v.rotor i).speed ∧ (v.rotor i).speed < 7/2
  tilts : ∀ i, 0 < (v.rotor i).wedge ∧ (v.rotor i).wedge < π/10
  phases : ∀ i, -(π/10) < (v.rotor i).phase ∧ (v.rotor i).phase < π/10
  indices : ∀ i, 13/10 < (v.rotor i).glass ∧ (v.rotor i).glass < 31/20
  distance : 50 < v.distance ∧ v.distance < 200
  gap : 2 < v.gap ∧ v.gap < 15
  beamX : -(π/90) < v.beam.1 ∧ v.beam.1 < π/90
  beamY : -(π/90) < v.beam.2 ∧ v.beam.2 < π/90
  offsetX : -5 < v.offset.1 ∧ v.offset.1 < 5
  offsetY : -5 < v.offset.2 ∧ v.offset.2 < 5

theorem centerInterior {t : ℝ} (lo : 0 < t) (hi : t < 1) :
    Interior (centralPath t) := by
  have angle {u : ℝ} (pos : 0 < u) (small : u < 1/10) :
      0 < arctan u ∧ arctan u < π/10 := by
    have a := Real.arctan_pos.mpr pos
    have b := Real.lt_tan a (Real.arctan_lt_pi_div_two u)
    rw [Real.tan_arctan] at b
    exact ⟨a, by linarith only [b,small,Real.pi_gt_three]⟩
  constructor
  · intro i
    simp only [centralPath]
    split_ifs <;> exact WitnessClock.speedPrior _
  · intro i
    simp only [centralPath]
    split_ifs <;> apply angle <;> linarith
  · intro i
    simp only [centralPath]
    split_ifs <;> constructor <;> linarith [Real.pi_pos]
  · intro i
    simp only [centralPath]
    split_ifs <;> norm_num
  · norm_num [centralPath]
  · norm_num [centralPath]
  · simp only [centralPath]; constructor <;> linarith [Real.pi_pos]
  · simp only [centralPath]; constructor <;> linarith [Real.pi_pos]
  · norm_num [centralPath]
  · norm_num [centralPath]

#print axioms centerInterior

end Wedge.Witness
end
