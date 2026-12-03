import Risley.P2EdgeNineRecovery
namespace Risley.P2EdgeNineOperational
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
def integerBudget : IntegerBudget 14 20 where
  matrixScale := Risley.P2EdgeNine.integerBudget.matrixScale
  errorScale := Risley.P2EdgeNine.integerBudget.errorScale
  matrix := Risley.P2EdgeNine.integerBudget.matrix
  forcing := ![785, 1088, 7863137, 17972343, 1557003, 1923401, 332618, 1626756, 350735191, 253693367, 1863299, 600918, 5231988, 1628909]
  errors := ![![25000001, 25000001, 31250000000, 31250000000, 12500000001, 12500000001, 750000001, 750000001, 250000000000, 75000000000, 7500000000, 7500000000, 7500000000, 7500000000], ![1402363, 1480167, 8436627197, 19608133170, 2144590268, 2195069663, 370331640, 1709992542, 366285617804, 265861786262, 1832287612, 612114170, 5161413285, 1554016147], ![745709, 930216, 4551962845, 12717084380, 1191531523, 1320088898, 230706827, 1079524126, 231463910067, 170339398351, 1191900994, 370943881, 3312634715, 926183159], ![466041, 585158, 2839640918, 7979893260, 745796246, 828593162, 144616860, 676738004, 145078917206, 106797786348, 748828727, 232030222, 2079950083, 578375764], ![292389, 367228, 1782599741, 5008517307, 468048906, 520116262, 90768756, 424775924, 91063575821, 67034128342, 470084762, 145642553, 1305700588, 363081094], ![183816, 230904, 1121817582, 3150407603, 294360892, 327179619, 57096984, 267226689, 57288890024, 42170105617, 295754522, 91640107, 821503761, 228503777], ![115927, 145662, 708638130, 1988548253, 185754785, 206537223, 36042321, 168712685, 36169915613, 26622872038, 186747012, 57873170, 518739149, 144354466], ![73476, 92361, 450281045, 1262048845, 117844432, 131100693, 22877045, 107112833, 22964425552, 16901337336, 118585667, 36759034, 329423361, 91736720], ![46933, 59032, 288732821, 807775750, 75380738, 83930954, 14644923, 68595037, 14707159512, 10822555123, 75965033, 23556568, 211046020, 58835350], ![30335, 38192, 187718326, 523723212, 48828608, 54436178, 9497458, 44510235, 9543971604, 7021551913, 49314765, 15301194, 137025818, 38262443], ![19957, 25161, 124554903, 346107881, 32225812, 35993376, 6278798, 29450239, 6315479639, 4644820989, 32650609, 10139188, 90741698, 25398402], ![13467, 17012, 85059459, 235046768, 21844252, 24461275, 4266201, 20033372, 4296735527, 3158674612, 22230676, 6911437, 61800694, 17354644], ![9409, 11917, 60363262, 165601219, 15352742, 17250347, 3007741, 14145087, 3034432217, 2229400204, 15715182, 4893152, 43704132, 12324952], ![6872, 8731, 44920973, 122177565, 11293666, 12741424, 2220839, 10463197, 2245125804, 1648333576, 11641105, 3631138, 32388524, 9179933], ![5285, 6739, 35265078, 95025190, 8755568, 9922040, 1728796, 8160948, 1751580450, 1284998464, 9093625, 2842012, 25312986, 7213384], ![4293, 5494, 29227309, 78047041, 7168514, 8159102, 1421126, 6721371, 1442970688, 1057808073, 7500708, 2348579, 20888714, 5983718], ![3673, 4715, 25451990, 67430822, 6176156, 7056763, 1228744, 5821223, 1250001064, 915748830, 6504679, 2040042, 18122276, 5214823], ![3285, 4228, 23091329, 60792624, 5555644, 6367482, 1108450, 5258371, 1129339378, 826920873, 5881872, 1847117, 16392452, 4734042], ![3043, 3923, 21615219, 56641818, 5167642, 5936480, 1033231, 4906424, 1053890677, 771377523, 5492437, 1726483, 15310809, 4433414], ![2891, 3733, 20692238, 54046365, 4925029, 5666979, 986198, 4686356, 1006713450, 736646927, 5248926, 1651051, 14634466, 4245434], ![2796, 3614, 20115097, 52423462, 4773327, 5498465, 956788, 4548750, 977214159, 714930285, 5096663, 1603885, 14211562, 4127894]]
  targetNumerator := 1
  targetDenominator := 1000
theorem budget_valid : integerBudget.Valid := by decide +kernel
def data : Data 14 18 20 where
  box := Risley.P2EdgeNine.data.box
  expressions := Risley.P2EdgeNine.data.expressions
  values := Risley.P2EdgeNine.data.values
  gradient := Risley.P2EdgeNine.data.gradient
  pointGradient := Risley.P2EdgeNine.data.pointGradient
  hessian := Risley.P2EdgeNine.data.hessian
  preconditioner := Risley.P2EdgeNine.data.preconditioner
  rounding := Risley.P2EdgeNine.data.rounding
  budget := integerBudget.toBudget
  noise := (1/20000000)
theorem valid : Valid data where
  radii := Risley.P2EdgeNine.valid.radii
  optical := Risley.P2EdgeNine.valid.optical
  gradient := Risley.P2EdgeNine.valid.gradient
  pointGradient := Risley.P2EdgeNine.valid.pointGradient
  hessian := Risley.P2EdgeNine.valid.hessian
  matrix := Risley.P2EdgeNine.valid.matrix
  initial := by decide +kernel
  forcing := by decide +kernel
  budget := integerBudget.toBudget_valid budget_valid
theorem recovery (y : Vec 18) (θ : Vec 14)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ((1/20000000) : ℝ)) :
    ∀ i, |run data y 20 i - θ i| ≤ (1/1000 : ℝ) := by
  have hn : (data.noise : ℝ) = ((1/20000000) : ℝ) := by norm_num [data]
  have result := valid.exact_recovery Risley.P2EdgeNine.rounding_nonnegative y θ truth_in_hardware_box
    (by intro a; rw [hn]; exact bounded_noise a)
  intro i
  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by
    norm_num [data, IntegerBudget.toBudget, integerBudget]
  simpa only [ht] using result i
#check recovery
#print axioms recovery
theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec 14)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis 2 k.val a θ| ≤
      ((1/20000000) : ℝ)) :
    ∀ i, |run data (Risley.P2EdgeNine.selectObservations y) 20 i - θ i| ≤ (1/1000 : ℝ) := by
  apply recovery (Risley.P2EdgeNine.selectObservations y) θ truth_in_hardware_box
  intro a
  fin_cases a
  · exact bounded_noise ⟨0, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨0, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨25, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨25, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨50, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨50, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨75, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨75, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨100, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨100, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨124, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨124, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨149, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨149, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨174, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨174, by decide⟩ ⟨1, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨0, by decide⟩
  · exact bounded_noise ⟨199, by decide⟩ ⟨1, by decide⟩
#check recovery_from_200
#print axioms recovery_from_200
end Risley.P2EdgeNineOperational
