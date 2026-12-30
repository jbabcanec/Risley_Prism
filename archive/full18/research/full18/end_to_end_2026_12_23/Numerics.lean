import Panels

/- Only this module asks Lean's evaluator to decide large closed Boolean
calculations. These twelve decisions trust its compiler and runtime. -/
namespace PhaseScan
theorem numeric_D1 : runD1.audit = true := by native_decide
theorem numeric_D2 : runD2.audit = true := by native_decide
theorem numeric_D3 : runD3.audit = true := by native_decide
theorem numeric_D4 : runD4.audit = true := by native_decide
theorem numeric_S1 : runS1.audit = true := by native_decide
theorem numeric_S2 : runS2.audit = true := by native_decide
theorem numeric_S3 : runS3.audit = true := by native_decide
theorem numeric_S4 : runS4.audit = true := by native_decide
theorem numeric_T1 : runT1.audit = true := by native_decide
theorem numeric_T2 : runT2.audit = true := by native_decide
theorem numeric_T3 : runT3.audit = true := by native_decide
theorem numeric_T4 : runT4.audit = true := by native_decide
end PhaseScan

#print axioms PhaseScan.numeric_D1
#print axioms PhaseScan.numeric_D2
#print axioms PhaseScan.numeric_D3
#print axioms PhaseScan.numeric_D4
#print axioms PhaseScan.numeric_S1
#print axioms PhaseScan.numeric_S2
#print axioms PhaseScan.numeric_S3
#print axioms PhaseScan.numeric_S4
#print axioms PhaseScan.numeric_T1
#print axioms PhaseScan.numeric_T2
#print axioms PhaseScan.numeric_T3
#print axioms PhaseScan.numeric_T4
