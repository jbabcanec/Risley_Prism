import PhysicalFoldChart
noncomputable section
open Real Filter Topology Set
namespace Wedge.Fold.Physical
open Wedge.AnalyticOptics

def lead (i : Fin 3) (z : ℝ) : Plane :=
  let a := freq i*z
  let y := ((i.val:ℝ)+1)/10
  (cos a - y*sin a,sin a + y*cos a)

/-- The constant and linear terms are functions of the scales and
timestamps only. No unknown coordinate enters the subtraction. -/
def base (time : Fin 9 → ℝ) (p : Scales) : Nine := fun k =>
  ((1:ℝ), (0:ℝ)) + p.2 • ∑ i : Fin 3, lead i (p.1*time k)

def residual (time : Fin 9 → ℝ) (w : Full) : Nine :=
  Record.trace time (pack w) - base time w.1

def normalized (time : Fin 9 → ℝ) (w : Full) : Coord :=
  Function.invFun (outputLinear time w.1.1 w.1.2) (residual time w)

variable {time : Fin 9 → ℝ}
theorem decoded (distinct : Function.Injective time) {w : Full}
    (hs : w.1.1 ≠ 0) (he : w.1.2 ≠ 0) :
    Record.trace time (pack w) =
      outputLinear time w.1.1 w.1.2 (normalized time w) + base time w.1 := by
  have h := Function.rightInverse_invFun (onto distinct hs he) (residual time w)
  exact (sub_eq_iff_eq_add.mp h.symm)

theorem decoder_injective (distinct : Function.Injective time) {s e : ℝ}
    (hs : s ≠ 0) (he : e ≠ 0) :
    Function.Injective (outputLinear time s e) := by
  refine (LinearMap.injective_iff_surjective_of_finrank_eq_finrank ?_).mpr (onto distinct hs he)
  norm_num [Coord,Idx,Nine,Plane,Module.finrank_pi_fintype,Module.finrank_prod]

theorem normalize_iff (distinct : Function.Injective time) {w : Full}
    (hs : w.1.1 ≠ 0) (he : w.1.2 ≠ 0) (x : Coord) :
    x = normalized time w ↔
    Record.trace time (pack w) = outputLinear time w.1.1 w.1.2 x + base time w.1 := by
  rw [decoded distinct hs he,add_left_inj]
  exact ⟨fun h => congrArg _ h.symm,fun h => (decoder_injective distinct hs he h).symm⟩

#print axioms decoded
#print axioms decoder_injective
#print axioms normalize_iff
end Wedge.Fold.Physical
