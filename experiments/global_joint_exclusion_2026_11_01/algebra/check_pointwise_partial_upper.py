"""Complete proof replay and tamper tests for a partial-upper certificate."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import hashlib,json,time,argparse
import pointwise_partial_upper_certificate as proof
from native_direction_caps import ROOT,plain


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());certificate=json.loads(a.certificate.read_text())
    start=time.perf_counter();assert proof.verify(record,certificate);seconds=time.perf_counter()-start;rejected=[]
    for key,value in [('uniform_partial_upper','512'),('derivative_coordinate','native_degrees'),('output_strip_abs_upper','100'),
            ('complete',False),('pending_cells',1),('global_recovery_proved',True),('scope','all native states without output conditioning'),
            ('all_physical_scalar_states_in_output_strip',False),('every_terminal_leaf_arithmetic_replayed',False)]:
        bad=deepcopy(certificate);bad[key]=value;assert not proof.verify(record,bad),key;rejected.append(key)
    bad=deepcopy(certificate);bad['source_hashes']['invented']='0'*64;assert not proof.verify(record,bad);rejected.append('source')
    changed=deepcopy(record);changed['eta']*=2;assert not proof.verify(changed,certificate);rejected.append('eta')
    bad=deepcopy(certificate);leaf=next(row for row in bad['rows'] if row['kind']=='bounded');leaf['dual_lambda']=str(F(leaf['dual_lambda'])+1)
    assert not proof.verify(record,bad);rejected.append('dual_lambda')
    bad=deepcopy(certificate);leaf=next(row for row in bad['rows'] if row['kind']=='bounded');leaf['partial_upper']=str(F(leaf['partial_upper'])-1)
    assert not proof.verify(record,bad);rejected.append('arithmetic_upper')
    bad=deepcopy(certificate);index=next(i for i,row in enumerate(bad['rows']) if row['kind']!='split');bad['rows'].pop(index)
    assert not proof.verify(record,bad);rejected.append('dropped_leaf')
    controls=dict(status='PASS',face_index=certificate['face_index'],uniform_partial_upper=certificate['uniform_partial_upper'],
        derivative_coordinate=certificate['derivative_coordinate'],scope=certificate['scope'],
        terminal_leaves_replayed=certificate['bounded_leaves']+certificate['impossible_leaves'],
        complete=True,pending_cells=0,replay_seconds=seconds,tampering_rejected=rejected,
        certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest(),global_recovery_proved=False)
    a.output.write_text(json.dumps(plain(controls),indent=2)+'\n');print(json.dumps(plain(controls)),flush=True)
