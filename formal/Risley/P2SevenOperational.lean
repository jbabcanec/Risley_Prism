import Risley.P2SevenRecovery
namespace Risley.P2SevenOperational
open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery
open scoped BigOperators
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
def integerBudget : IntegerBudget 14 14 where
  matrixScale := Risley.P2Seven.integerBudget.matrixScale
  errorScale := Risley.P2Seven.integerBudget.errorScale
  matrix := Risley.P2Seven.integerBudget.matrix
  forcing := ![962, 746, 12245935, 21824385, 2092223, 1250392, 430742, 2482566, 298580408, 240911608, 2057663, 2101172, 6119606, 5425680]
  errors := ![![25000001, 25000001, 12500000001, 12500000001, 12500000001, 12500000001, 750000001, 750000001, 250000000000, 75000000000, 7500000000, 7500000000, 7500000000, 7500000000], ![1607831, 953609, 7227963762, 17557606643, 2856859050, 1439637250, 285113561, 2179256400, 281096559370, 215637908889, 1529553957, 1442008456, 5949993111, 5670462911], ![598350, 456425, 4212822508, 10538473856, 1064479205, 564372802, 187894865, 1252374310, 157965797434, 124105533226, 884721717, 992676461, 2519175154, 2546124109], ![335022, 257826, 2420805742, 6062865526, 593851227, 315502287, 108394127, 719057210, 90622896376, 71238981901, 507683518, 573252049, 1424983922, 1439423123], ![192457, 148190, 1394620695, 3489396826, 341236644, 181371894, 62410917, 413755740, 52137514427, 40989401383, 292250563, 330008179, 819826252, 827819936], ![111156, 85589, 807770410, 2017339529, 197247337, 104897129, 36099164, 239159816, 30130476803, 23690590823, 169056960, 190807801, 474374484, 478673695], ![64670, 49793, 472176193, 1175524057, 114919350, 61170998, 21052201, 139315940, 17545654856, 13798157194, 98608104, 111202567, 276842833, 279029255], ![38087, 29323, 280264752, 694126876, 67840001, 36166146, 12447499, 82219657, 10348955131, 8141113628, 58321536, 65679794, 163883735, 164861943], ![22885, 17617, 170519135, 418837231, 40917429, 21866990, 7526853, 49568833, 6233482735, 4906102046, 35283439, 39647341, 99287469, 99574754], ![14192, 10922, 107760474, 261411265, 25521591, 13689930, 4712953, 30897270, 3880025996, 3056141980, 22108971, 24760536, 62347708, 62239885], ![9221, 7094, 71871526, 171386252, 16717378, 9013824, 3103807, 20219821, 2534187011, 1998230778, 14575068, 16247426, 41223460, 40889695], ![6378, 4905, 51348254, 119904981, 11682657, 6339776, 2183608, 14113867, 1764562285, 1393258909, 10266768, 11379157, 29143473, 28680499], ![4752, 3653, 39611908, 90465120, 8803517, 4810603, 1657388, 10622142, 1324447859, 1047302215, 7803042, 8595211, 22235455, 21698593], ![3823, 2938, 32900386, 73629712, 7157050, 3936130, 1356464, 8625372, 1072764912, 849464166, 6394141, 7003192, 18285038, 17705924], ![3291, 2528, 29062456, 64002490, 6215565, 3436085, 1184382, 7483535, 928842308, 736332075, 5588472, 6092797, 16026077, 15422795]]
  targetNumerator := 1
  targetDenominator := 1000
theorem budget_valid : integerBudget.Valid := by decide +kernel
def data : Data 14 14 14 where
  box := Risley.P2Seven.data.box
  expressions := Risley.P2Seven.data.expressions
  values := Risley.P2Seven.data.values
  gradient := Risley.P2Seven.data.gradient
  pointGradient := Risley.P2Seven.data.pointGradient
  hessian := Risley.P2Seven.data.hessian
  preconditioner := Risley.P2Seven.data.preconditioner
  rounding := Risley.P2Seven.data.rounding
  budget := integerBudget.toBudget
  noise := (1/20000000)
theorem valid : Valid data where
  radii := Risley.P2Seven.valid.radii
  optical := Risley.P2Seven.valid.optical
  gradient := Risley.P2Seven.valid.gradient
  pointGradient := Risley.P2Seven.valid.pointGradient
  hessian := Risley.P2Seven.valid.hessian
  matrix := Risley.P2Seven.valid.matrix
  initial := by decide +kernel
  forcing := by decide +kernel
  budget := integerBudget.toBudget_valid budget_valid
theorem recovery (y : Vec 14) (θ : Vec 14)
    (truth_in_hardware_box : θ ∈ Domain data.box)
    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ((1/20000000) : ℝ)) :
    ∀ i, |run data y 14 i - θ i| ≤ (1/1000 : ℝ) := by
  have hn : (data.noise : ℝ) = ((1/20000000) : ℝ) := by norm_num [data]
  have result := valid.exact_recovery Risley.P2Seven.rounding_nonnegative y θ truth_in_hardware_box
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
    ∀ i, |run data (Risley.P2Seven.selectObservations y) 14 i - θ i| ≤ (1/1000 : ℝ) := by
  apply recovery (Risley.P2Seven.selectObservations y) θ truth_in_hardware_box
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
end Risley.P2SevenOperational
