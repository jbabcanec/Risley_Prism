"""Exact endpoint/extremum, retention and mutation controls for the new kernel."""
from directed_rotor_magnitude import *
import json,time
from check_sampled_sign_cones import encode

def main():
 started=time.perf_counter();trig=TrigRanges(96);point=DyadicContext(160)
 exact=[((F(0),F(0)),(F(0),F(0))),((F(1,4),F(1,4)),(F(1),F(1))),
  ((F(-1,4),F(-1,4)),(F(-1),F(-1))),((F(-1),F(0)),(F(-1),F(1))),
  ((F(1,4),F(3,4)),(F(-1),F(1))),((F(-3,4),F(-1,4)),(F(-1),F(1)))]
 for interval,expected in exact:assert trig.sine(*interval)==expected
 assert trig.sine(F(-1,8),F(1,4))[1]==1
 assert trig.sine(F(3,4),F(9,8))[0]==-1
 checked=0
 for speed in ((F(-261,100),F(-13,5)),(F(0),F(1,100)),(F(349,100),F(7,2))):
  for k,l in ((0,0),(0,199),(5,62),(51,50)):
   for axis in (0,1):
    bounds=trig.difference(speed,k,l,axis)[-1]
    for n in (speed[0],sum(speed)/2,speed[1]):
     for phase in (F(-1,20),F(0),F(1,20)):
      a=point.sincos_turns(n*F(k,20)+phase)[1-axis]
      b=point.sincos_turns(n*F(l,20)+phase)[1-axis]
      if (n*F(k-l,20)).denominator==1:
       assert bounds[0]<=0<=bounds[1]
       if k==l:assert bounds==(0,0)
      else:
       difference=a-b
       assert bounds[0]<=difference.lower<=difference.upper<=bounds[1]
      checked+=1
 record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());kernel=Kernel(record)
 zero=((F(0),F(0)),)*3;caps=(F(4096),F(1024),F(1024));rows=[(0,0,1)]
 report=kernel.evaluate(zero,(1,-1,1),caps,pairs=rows)
 assert report['status']=='CONDITIONAL_CONTRADICTION' and report['actual_exclusion_proved'] is False
 assert kernel.verify_conditional(zero,(1,-1,1),caps,report,pairs=rows)
 for field in ('partial_caps','speed_intervals','wedge_signs','record_binding','source_hashes'):
  changed=deepcopy(report)
  if field=='partial_caps':changed[field]=(F(4095),*caps[1:])
  elif field=='speed_intervals':changed[field]=((F(0),F(1,100)),*zero[1:])
  elif field=='wedge_signs':changed[field]=(-1,-1,1)
  elif field=='record_binding':changed[field]='0'*64
  else:changed[field]={}
  assert not kernel.verify_conditional(zero,(1,-1,1),caps,changed,pairs=rows)
 poisoned=deepcopy(report);poisoned['witness']['factor_enclosures'][0]['rotor_difference']=(F(-9),F(-8));poisoned['source_hashes'].clear()
 assert kernel.verify_conditional(zero,(1,-1,1),caps,report,pairs=rows)
 # The actual return object must also be mutation-isolated from cached factors.
 returned=kernel.evaluate(zero,(1,-1,1),caps,pairs=rows)
 returned['witness']['factor_enclosures'][0]['rotor_difference']=(F(-9),F(-8));returned['source_hashes'].clear()
 assert kernel.verify_conditional(zero,(1,-1,1),caps,report,pairs=rows)
 try:certify_exclusion(record,zero,(1,-1,1),(),{},pairs=rows)
 except (ValueError,KeyError,TypeError):refused=True
 else:raise AssertionError('Missing optical proofs promoted a conditional contradiction')
 # Blind candidate is only a retention control; it never initializes the checker.
 candidate_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
 candidate=json.loads(candidate_path.read_text())['result']['parameters']
 bins=tuple((F((F(n)*100).__floor__(),100),F((F(n)*100).__floor__()+1,100)) for n in candidate[:3])
 wedges=tuple(1 if v>=0 else -1 for v in candidate[3:6])
 candidate_report=kernel.evaluate(bins,wedges,caps)
 assert candidate_report['status']=='RETAINED'
 result=dict(schema='directed_rotor_magnitude_controls.v1',source_hashes=sources(),
  exact_boundary_groups=8,independent160bit_point_checks=checked,tamper_groups=5,
  direct_return_mutation_isolated=True,missing_optical_gate_refused=True,
  candidate_file_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
  blind_candidate_cell_retained=candidate_report,candidate_used_only_for_retention_control=True,
  seconds=time.perf_counter()-started,actual_exclusions_proved=False,global_recovery_proved=False)
 path=HERE/'directed_rotor_magnitude_controls.json'
 if path.exists():raise FileExistsError(path)
 path.write_text(json.dumps(result,indent=2,default=encode)+'\n')
 print(json.dumps(dict(boundary_groups=8,independent_point_checks=checked,candidate_retained=True,candidate_rows=candidate_report['evaluated_pair_count'],seconds=result['seconds'])),flush=True)

if __name__=='__main__':main()
