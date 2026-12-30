import Complete
import Field
import Panels

namespace PhaseScan

theorem rule_D1 (ok : runD1.audit = true) : runD1.Complete := by
  apply runD1.certified ptsD1 (17999998053827513/500000000000000) _ _ (fun sub he budget p cov =>
    field_D1 sub he budget p cov) ok
  · rw [show runD1.four = (fun i => if i=0 then (-3612425970000000,4700038090000000) else if i=1 then (5943023370000000,776865800000000) else if i=2 then (-2369440690000000,-5476903890000000) else (-77686580000000,-77686580000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsD1]
  · rw [show runD1.radiusSq = 35999996107655026000000000000000 from rfl]
    norm_num [iScale]

theorem rule_D2 (ok : runD2.audit = true) : runD2.Complete := by
  apply runD2.certified ptsD2 (287999958118561/8000000000000) _ _ (fun sub he budget p cov =>
    field_D2 sub he budget p cov) ok
  · rw [show runD2.four = (fun i => if i=0 then (1779719300000000,5493916100000000) else if i=1 then (-4952262400000000,-3133853550000000) else if i=2 then (2940405800000000,-4913572850000000) else (-77379100000000,-851170100000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsD2]
  · rw [show runD2.radiusSq = 35999994764820125000000000000000 from rfl]
    norm_num [iScale]

theorem rule_D3 (ok : runD3.audit = true) : runD3.Complete := by
  apply runD3.certified ptsD3 (11250002041964649/312500000000000) _ _ (fun sub he budget p cov =>
    field_D3 sub he budget p cov) ok
  · rw [show runD3.four = (fun i => if i=0 then (-4643475120000000,3594948480000000) else if i=1 then (5205185820000000,2321737560000000) else if i=2 then (-823842360000000,-5617107000000000) else (-74894760000000,112342140000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsD3]
  · rw [show runD3.radiusSq = 36000006534286876800000000000000 from rfl]
    norm_num [iScale]

theorem rule_D4 (ok : runD4.audit = true) : runD4.Complete := by
  apply runD4.certified ptsD4 (17999996090383593/500000000000000) _ _ (fun sub he budget p cov =>
    field_D4 sub he budget p cov) ok
  · rw [show runD4.four = (fun i => if i=0 then (-2829964500000000,4603408920000000) else if i=1 then (5735394720000000,-75465720000000) else if i=2 then (-2679033060000000,-4980737520000000) else (75465720000000,-150931440000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsD4]
  · rw [show runD4.radiusSq = 35999992180767186000000000000000 from rfl]
    norm_num [iScale]

theorem rule_S1 (ok : runS1.audit = true) : runS1.Complete := by
  apply runS1.certified ptsS1 (2812501186927173/78125000000000) _ _ (fun sub he budget p cov =>
    field_S1 sub he budget p cov) ok
  · rw [show runS1.four = (fun i => if i=0 then (-4393457880000000,3851533560000000) else if i=1 then (5651496480000000,1664481840000000) else if i=2 then (-1258038600000000,-5806332000000000) else (77417760000000,-135481080000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsS1]
  · rw [show runS1.radiusSq = 36000015192667814400000000000000 from rfl]
    norm_num [iScale]

theorem rule_S2 (ok : runS2.audit = true) : runS2.Complete := by
  apply runS2.certified ptsS2 (8999998582548753/250000000000000) _ _ (fun sub he budget p cov =>
    field_S2 sub he budget p cov) ok
  · rw [show runS2.four = (fun i => if i=0 then (-5062047900000000,3057890160000000) else if i=1 then (5144693580000000,2933921640000000) else if i=2 then (-41322840000000,-5805859020000000) else (103307100000000,41322840000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsS2]
  · rw [show runS2.radiusSq = 35999994330195012000000000000000 from rfl]
    norm_num [iScale]

theorem rule_S3 (ok : runS3.audit = true) : runS3.Complete := by
  apply runS3.certified ptsS3 (22500003262624969/625000000000000) _ _ (fun sub he budget p cov =>
    field_S3 sub he budget p cov) ok
  · rw [show runS3.four = (fun i => if i=0 then (4062487800000000,4101178160000000) else if i=1 then (-4159213700000000,3946416720000000) else if i=2 then (735116840000000,-5726173280000000) else (193451800000000,773807200000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsS3]
  · rw [show runS3.radiusSq = 36000005220199950400000000000000 from rfl]
    norm_num [iScale]

theorem rule_S4 (ok : runS4.audit = true) : runS4.Complete := by
  apply runS4.certified ptsS4 (4500002055396249/125000000000000) _ _ (fun sub he budget p cov =>
    field_S4 sub he budget p cov) ok
  · rw [show runS4.four = (fun i => if i=0 then (-782863080000000,5624253180000000) else if i=1 then (5521244880000000,-2348589240000000) else if i=2 then (-4017323700000000,-4079128680000000) else (247219920000000,-267821580000000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsS4]
  · rw [show runS4.radiusSq = 36000016443169992000000000000000 from rfl]
    norm_num [iScale]

theorem rule_T1 (ok : runT1.audit = true) : runT1.Complete := by
  apply runT1.certified ptsT1 (2043863485333308241178697/200000000000000000000000) _ _ (fun sub he budget p cov =>
    field_T1 sub he budget p cov) ok
  · rw [show runT1.four = (fun i => if i=0 then (-2180463528067000,-1302196355614000) else if i=1 then (-322703338067000,3114855844386000) else if i=2 then (2210606011933000,-964421775614000) else (-62876738067000,-132976655614000)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsT1]
  · rw [show runT1.radiusSq = 10219317426666541205893485000000 from rfl]
    norm_num [iScale]

theorem rule_T2 (ok : runT2.audit = true) : runT2.Complete := by
  apply runT2.certified ptsT2 (210961847968114102891152713/20000000000000000000000000) _ _ (fun sub he budget p cov =>
    field_T2 sub he budget p cov) ok
  · rw [show runT2.four = (fun i => if i=0 then (-1918445927431400,2488436361656300) else if i=1 then (-1156500870431400,-2961407944343700) else if i=2 then (3156883011568600,447973327656300) else (83274137568600,-4027977343700)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsT2]
  · rw [show runT2.radiusSq = 10548092398405705144557635650000 from rfl]
    norm_num [iScale]

theorem rule_T3 (ok : runT3.audit = true) : runT3.Complete := by
  apply runT3.certified ptsT3 (3203938665899980535211217/312500000000000000000000) _ _ (fun sub he budget p cov =>
    field_T3 sub he budget p cov) ok
  · rw [show runT3.four = (fun i => if i=0 then (-2672194990855200,-1628146749585600) else if i=1 then (13582545144800,3136525898414400) else if i=2 then (2789746825144800,-1563584789585600) else (78144505144800,-1185357585600)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsT3]
  · rw [show runT3.radiusSq = 10252603730879937712675894400000 from rfl]
    norm_num [iScale]

theorem rule_T4 (ok : runT4.audit = true) : runT4.Complete := by
  apply runT4.certified ptsT4 (129438411607284010140135501/12500000000000000000000000) _ _ (fun sub he budget p cov =>
    field_T4 sub he budget p cov) ok
  · rw [show runT4.four = (fun i => if i=0 then (-2065678758811800,2304807114607800) else if i=1 then (-793172457811800,-3055143668392200) else if i=2 then (2972932049188200,942325620607800) else (42311477188200,68280888607800)) from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,ptsT4]
  · rw [show runT4.radiusSq = 10355072928582720811210840080000 from rfl]
    norm_num [iScale]

end PhaseScan

#print axioms PhaseScan.rule_D1
#print axioms PhaseScan.rule_D2
#print axioms PhaseScan.rule_D3
#print axioms PhaseScan.rule_D4
#print axioms PhaseScan.rule_S1
#print axioms PhaseScan.rule_S2
#print axioms PhaseScan.rule_S3
#print axioms PhaseScan.rule_S4
#print axioms PhaseScan.rule_T1
#print axioms PhaseScan.rule_T2
#print axioms PhaseScan.rule_T3
#print axioms PhaseScan.rule_T4
