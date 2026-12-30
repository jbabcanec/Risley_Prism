import PanelRules
import Numerics

namespace PhaseScan

theorem verified_D1 : runD1.Complete := rule_D1 numeric_D1
theorem verified_D2 : runD2.Complete := rule_D2 numeric_D2
theorem verified_D3 : runD3.Complete := rule_D3 numeric_D3
theorem verified_D4 : runD4.Complete := rule_D4 numeric_D4
theorem verified_S1 : runS1.Complete := rule_S1 numeric_S1
theorem verified_S2 : runS2.Complete := rule_S2 numeric_S2
theorem verified_S3 : runS3.Complete := rule_S3 numeric_S3
theorem verified_S4 : runS4.Complete := rule_S4 numeric_S4
theorem verified_T1 : runT1.Complete := rule_T1 numeric_T1
theorem verified_T2 : runT2.Complete := rule_T2 numeric_T2
theorem verified_T3 : runT3.Complete := rule_T3 numeric_T3
theorem verified_T4 : runT4.Complete := rule_T4 numeric_T4

end PhaseScan

#print axioms PhaseScan.verified_D1
#print axioms PhaseScan.verified_D2
#print axioms PhaseScan.verified_D3
#print axioms PhaseScan.verified_D4
#print axioms PhaseScan.verified_S1
#print axioms PhaseScan.verified_S2
#print axioms PhaseScan.verified_S3
#print axioms PhaseScan.verified_S4
#print axioms PhaseScan.verified_T1
#print axioms PhaseScan.verified_T2
#print axioms PhaseScan.verified_T3
#print axioms PhaseScan.verified_T4
