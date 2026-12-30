import Risley.P3NineRecovery
namespace Risley.P3NineOperational
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
def integerBudget : IntegerBudget 18 4 where
  matrixScale := Risley.P3Nine.integerBudget.matrixScale
  errorScale := Risley.P3Nine.integerBudget.errorScale
  matrix := Risley.P3Nine.integerBudget.matrix
  forcing := ![4942, 3177, 1047, 33633937, 48529866, 61351678, 2832065, 5594921, 6392888, 1275260, 2594126, 5419255, 413296800, 268136293, 8448652, 5346014, 32130342, 10158198]
  errors := ![![2500000, 2500000, 2500000, 5000000000, 5000000000, 5000000000, 5000000000, 5000000000, 5000000000, 100000000, 100000000, 100000000, 50000000000, 25000000000, 2500000000, 2500000000, 2500000000, 2500000000], ![141094, 93173, 30958, 1101467362, 1374339374, 1832719660, 89686314, 147978204, 185767355, 39317037, 74940326, 159114925, 11805267665, 7521737938, 229738863, 140827844, 861461437, 286182062], ![32775, 22131, 7701, 278860693, 332170868, 463801765, 18730457, 35436828, 49449571, 10073555, 18261726, 40224226, 3013134668, 1933026214, 56296074, 34524526, 214731630, 67230401], ![11871, 7892, 2710, 94748704, 119112492, 161580029, 6794686, 13028886, 17134157, 3468040, 6492558, 14085921, 1060729491, 683007584, 20360676, 12610884, 77605528, 24383644], ![7381, 4838, 1632, 55129882, 73381855, 96629683, 4225859, 8211747, 10170038, 2046503, 3966868, 8469788, 641150929, 414083770, 12641015, 7903454, 48130050, 15164523]]
  targetNumerator := 1
  targetDenominator := 1000
theorem budget_valid : integerBudget.Valid := by decide +kernel
def data : Data 18 18 4 where
  box := Risley.P3Nine.data.box
  expressions := Risley.P3Nine.data.expressions
  values := Risley.P3Nine.data.values
  gradient := Risley.P3Nine.data.gradient
  pointGradient := Risley.P3Nine.data.pointGradient
  hessian := Risley.P3Nine.data.hessian
  preconditioner := Risley.P3Nine.data.preconditioner
  rounding := Risley.P3Nine.data.rounding
  budget := integerBudget.toBudget
  noise := (1/10000000)
theorem valid : Valid data where
  radii := Risley.P3Nine.valid.radii
  optical := Risley.P3Nine.valid.optical
  gradient := Risley.P3Nine.valid.gradient
  pointGradient := Risley.P3Nine.valid.pointGradient
  hessian := Risley.P3Nine.valid.hessian
  matrix := Risley.P3Nine.valid.matrix
  initial := by decide +kernel
  forcing := by decide +kernel
  budget := integerBudget.toBudget_valid budget_valid
theorem recovery (y : Vec 18) (θ : Vec 18)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ((1/10000000) : ℝ)) :
    ∀ i, |run data y 4 i - θ i| ≤ (1/1000 : ℝ) := by
  have hn : (data.noise : ℝ) = ((1/10000000) : ℝ) := by norm_num [data]
  have result := valid.exact_recovery Risley.P3Nine.rounding_nonnegative y θ truth_in_hardware_box
    (by intro a; rw [hn]; exact bounded_noise a)
  intro i
  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by
    norm_num [data, IntegerBudget.toBudget, integerBudget]
  simpa only [ht] using result i
#check recovery
#print axioms recovery
theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec 18)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis 3 k.val a θ| ≤
      ((1/10000000) : ℝ)) :
    ∀ i, |run data (Risley.P3Nine.selectObservations y) 4 i - θ i| ≤ (1/1000 : ℝ) := by
  apply recovery (Risley.P3Nine.selectObservations y) θ truth_in_hardware_box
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
end Risley.P3NineOperational
