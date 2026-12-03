import Risley.RationalStep
import Risley.IntegerBudget
import Mathlib.Data.Fin.VecNotation

/-! Rejection controls for the exact certificate rules. These are negative
mathematical statements, not deliberately broken theorem files. -/
namespace Risley.CheckerControls
open Risley.RationalEnclosure Risley.UniformRecovery

example : AddOK ⟨2,1⟩ ⟨3,1⟩ ⟨5,2⟩ := by decide +kernel
example : ¬AddOK ⟨2,1⟩ ⟨3,1⟩ ⟨5,1⟩ := by decide +kernel
example : ¬InvOK ⟨1,1⟩ ⟨1,1⟩ := by decide +kernel
example : ¬SqrtOK ⟨4,0⟩ ⟨3,0⟩ := by decide +kernel
example : SqrtOK ⟨4,0⟩ ⟨2,0⟩ := by decide +kernel

def impossibleBudget : IntegerBudget 1 1 where
  matrixScale := 1
  errorScale := 1000
  matrix := ![![0]]
  forcing := ![2]
  errors := ![![0], ![1]]
  targetNumerator := 1
  targetDenominator := 1000

theorem reject_noise_above_target : ¬impossibleBudget.Valid := by decide +kernel
#print axioms reject_noise_above_target
end Risley.CheckerControls
