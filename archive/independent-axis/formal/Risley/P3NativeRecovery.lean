import Risley.P3NativeMatrix00
import Risley.P3NativeMatrix01
import Risley.P3NativeMatrix02
import Risley.P3NativeMatrix03
import Risley.P3NativeMatrix04
import Risley.P3NativeMatrix05
import Risley.P3NativeMatrix06
import Risley.P3NativeMatrix07
import Risley.P3NativeMatrix08
import Risley.P3NativeMatrix09
import Risley.P3NativeMatrix10
import Risley.P3NativeMatrix11
import Risley.P3NativeMatrix12
import Risley.P3NativeMatrix13
import Risley.P3NativeMatrix14
import Risley.P3NativeMatrix15
import Risley.P3NativeMatrix16
import Risley.P3NativeMatrix17
import Risley.P3NativeData
namespace Risley.P3Native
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
    · exact matrix_row_14
    · exact matrix_row_15
    · exact matrix_row_16
    · exact matrix_row_17
theorem recovery (y : Vec 18) (θ : Vec 18)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ((1/10000000) : ℝ)) :
    ∀ i, |run data y 4 i - θ i| ≤ (1/1000 : ℝ) := by
  have hn : (data.noise : ℝ) = ((1/10000000) : ℝ) := by norm_num [data, noiseAllowance]
  have result := valid.exact_recovery rounding_nonnegative y θ truth_in_hardware_box
    (by intro a; rw [hn]; exact bounded_noise a)
  intro i
  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by
    norm_num [data, IntegerBudget.toBudget, integerBudget]
  simpa only [ht] using result i
#check recovery
#print axioms recovery
def selectObservations (y : Fin 200 → Fin 2 → ℝ) : Vec 18 := ![y ⟨0, by decide⟩ ⟨0, by decide⟩, y ⟨0, by decide⟩ ⟨1, by decide⟩, y ⟨17, by decide⟩ ⟨0, by decide⟩, y ⟨17, by decide⟩ ⟨1, by decide⟩, y ⟨39, by decide⟩ ⟨0, by decide⟩, y ⟨39, by decide⟩ ⟨1, by decide⟩, y ⟨63, by decide⟩ ⟨0, by decide⟩, y ⟨63, by decide⟩ ⟨1, by decide⟩, y ⟨88, by decide⟩ ⟨0, by decide⟩, y ⟨88, by decide⟩ ⟨1, by decide⟩, y ⟨112, by decide⟩ ⟨0, by decide⟩, y ⟨112, by decide⟩ ⟨1, by decide⟩, y ⟨139, by decide⟩ ⟨0, by decide⟩, y ⟨139, by decide⟩ ⟨1, by decide⟩, y ⟨167, by decide⟩ ⟨0, by decide⟩, y ⟨167, by decide⟩ ⟨1, by decide⟩, y ⟨199, by decide⟩ ⟨0, by decide⟩, y ⟨199, by decide⟩ ⟨1, by decide⟩]
theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec 18)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis 3 k.val a θ| ≤
      ((1/10000000) : ℝ)) : ∀ i, |run data (selectObservations y) 4 i - θ i| ≤ (1/1000 : ℝ) := by
  apply recovery (selectObservations y) θ truth_in_hardware_box
  intro a
  fin_cases a
  · exact bounded_noise ⟨0, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨0, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨17, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨17, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨39, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨39, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨63, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨63, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨88, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨88, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨112, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨112, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨139, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨139, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨167, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨167, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨1, by decide⟩
#check recovery_from_200
#print axioms recovery_from_200
theorem native_hardware_box (θ : Vec 18) (h : θ ∈ Domain data.box) :
    ∀ i, (nativeLower i : ℝ) ≤ θ i ∧ θ i ≤ (nativeUpper i : ℝ) := by
  have hb := (domain_iff data.box θ).mp h
  intro i
  have hl : (nativeLower i : ℝ) ≤ lower data.box i := by
    change (nativeLower i : ℝ) ≤ ((hardwareBox i).mid : ℝ) - ((hardwareBox i).rad : ℝ)
    exact_mod_cast (native_box_rational i).1
  have hu : upper data.box i ≤ (nativeUpper i : ℝ) := by
    change ((hardwareBox i).mid : ℝ) + ((hardwareBox i).rad : ℝ) ≤ (nativeUpper i : ℝ)
    exact_mod_cast (native_box_rational i).2
  exact ⟨hl.trans (hb i).1, (hb i).2.trans hu⟩
#print axioms native_hardware_box
end Risley.P3Native
