from amplitude_phase import *
from copy import deepcopy
import linear_dual as dual
row=lambda terms,rhs:dict(coefficients=terms,rhs=F(rhs),rule='control')
bounds=((F(0),F(1)),)
rows=[row([(0,F(1))],F(1,4)),row([(0,F(-1))],F(-3,4))]
proof=dual.exact_certificate(rows,bounds,[F(1),F(1)]);assert proof['exact_margin']==F(1,2) and dual.verify(rows,bounds,proof)
# A nonstationary weighted row also excludes using the finite box itself.
nonstationary=[row([(0,F(-1))],F(-2))];p2=dual.exact_certificate(nonstationary,bounds,[F(1)]);assert p2['exact_margin']==1 and dual.verify(nonstationary,bounds,p2)
feasible=[row([(0,F(1))],F(2))];p3=dual.exact_certificate(feasible,bounds,[F(1)]);assert not p3['infeasibility_proved'] and not dual.verify(feasible,bounds,p3)
near=[row([(0,F(1))],F(-1,10**100))];p4=dual.exact_certificate(near,bounds,[F(1)]);assert p4['exact_margin']==F(1,10**100) and dual.verify(near,bounds,p4)
negative=False
try:dual.exact_certificate(rows,bounds,[F(-1),F(1)])
except ValueError:negative=True
assert negative
tampered=deepcopy(proof);tampered['exact_margin']+=1;assert not dual.verify(rows,bounds,tampered)
assert not dual.verify(rows,((F(-1),F(1)),),proof)
report=dict(status='pass',contradictory_rows_proved=True,nonstationary_bounded_certificate_proved=True,
 feasible_control_refused=True,exact_tiny_margin_preserved=True,negative_weight_rejected=True,margin_and_box_tampering_rejected=True,
 source_sha256=sha(HERE/'linear_dual.py'),global_recovery_proved=False)
save(HERE/'linear_relaxation/dual_controls.json',report);print(json.dumps(report),flush=True)
