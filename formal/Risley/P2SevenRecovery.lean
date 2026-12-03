import Risley.P2SevenMatrix00
import Risley.P2SevenMatrix01
import Risley.P2SevenMatrix02
import Risley.P2SevenMatrix03
import Risley.P2SevenMatrix04
import Risley.P2SevenMatrix05
import Risley.P2SevenMatrix06
import Risley.P2SevenMatrix07
import Risley.P2SevenMatrix08
import Risley.P2SevenMatrix09
import Risley.P2SevenMatrix10
import Risley.P2SevenMatrix11
import Risley.P2SevenMatrix12
import Risley.P2SevenMatrix13
import Risley.P2SevenData
namespace Risley.P2Seven
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
theorem valid : Valid data where
  radii := radii_valid
  optical := optical_valid
  gradient := gradient_valid
  pointGradient := pointGradient_valid
  hessian := hessian_valid
  initial := initial_valid
  forcing := forcing_valid
  budget := integerBudget.toBudget_valid integer_budget_valid
  matrix := by
    intro i
    fin_cases i
    · exact matrix_row_0
    · exact matrix_row_1
    · exact matrix_row_2
    · exact matrix_row_3
    · exact matrix_row_4
    · exact matrix_row_5
    · exact matrix_row_6
    · exact matrix_row_7
    · exact matrix_row_8
    · exact matrix_row_9
    · exact matrix_row_10
    · exact matrix_row_11
    · exact matrix_row_12
    · exact matrix_row_13
theorem recovery (y : Vec 14) (θ : Vec 14)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ((1/100000000) : ℝ)) :
    ∀ i, |run data y 12 i - θ i| ≤ (1/1000 : ℝ) := by
  have hn : (data.noise : ℝ) = ((1/100000000) : ℝ) := by norm_num [data, noiseAllowance]
  have result := valid.exact_recovery rounding_nonnegative y θ truth_in_hardware_box
    (by intro a; rw [hn]; exact bounded_noise a)
  intro i
  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by
    norm_num [data, IntegerBudget.toBudget, integerBudget]
  simpa only [ht] using result i
#check recovery
#print axioms recovery
def selectObservations (y : Fin 200 → Fin 2 → ℝ) : Vec 14 := ![y ⟨0, by decide⟩ ⟨0, by decide⟩, y ⟨0, by decide⟩ ⟨1, by decide⟩, y ⟨33, by decide⟩ ⟨0, by decide⟩, y ⟨33, by decide⟩ ⟨1, by decide⟩, y ⟨66, by decide⟩ ⟨0, by decide⟩, y ⟨66, by decide⟩ ⟨1, by decide⟩, y ⟨100, by decide⟩ ⟨0, by decide⟩, y ⟨100, by decide⟩ ⟨1, by decide⟩, y ⟨133, by decide⟩ ⟨0, by decide⟩, y ⟨133, by decide⟩ ⟨1, by decide⟩, y ⟨166, by decide⟩ ⟨0, by decide⟩, y ⟨166, by decide⟩ ⟨1, by decide⟩, y ⟨199, by decide⟩ ⟨0, by decide⟩, y ⟨199, by decide⟩ ⟨1, by decide⟩]
theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec 14)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis 2 k.val a θ| ≤
      ((1/100000000) : ℝ)) : ∀ i, |run data (selectObservations y) 12 i - θ i| ≤ (1/1000 : ℝ) := by
  apply recovery (selectObservations y) θ truth_in_hardware_box
  intro a
  fin_cases a
  · exact bounded_noise ⟨0, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨0, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨33, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨33, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨66, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨66, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨100, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨100, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨133, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨133, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨166, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨166, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨1, by decide⟩
#check recovery_from_200
#print axioms recovery_from_200
end Risley.P2Seven
