"""Complete-only gate and independent native AD checks for third256."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import json,time
import later_partial_upper_target_v2_certificate as gate
from native_direction_caps import ROOT,HERE

def main():
    started=time.perf_counter()
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    path=HERE/'third_partial_upper_256_v5_checkpoint_01.json'
    proof=json.loads(path.read_text())
    assert proof['face_index']==2 and F(proof['uniform_partial_upper'])==256
    assert gate.verify(record,proof)
    R=F(proof['output_strip_abs_upper'])
    rows_path=HERE/'later_partial_upper_v2_controls.json'
    rows=json.loads(rows_path.read_text())['rows'];checks=0
    for row in rows:
        for item in row['rows']:
            cell=tuple(tuple(map(F,p)) for p in item['box']);face=item['face_index']
            fresh=gate.kernel.enclosure(cell,face,R,bits=96)
            assert fresh['kind']=='bounded'
            assert fresh['partial_upper']>=F(item['independent_derivative_interval'][1])
            checks+=1
    tests=[]
    for kind in ('partial','pending','target','scope','source','record','leaf','dropped_leaf','split','global'):
        bad=deepcopy(proof);data=record
        if kind=='partial':bad['complete']=False
        elif kind=='pending':bad['pending_cells']=1
        elif kind=='target':bad['uniform_partial_upper']='128'
        elif kind=='scope':bad['all_physical_scalar_states_in_output_strip']=False
        elif kind=='source':bad['source_hashes']['invented']='0'*64
        elif kind=='record':data=deepcopy(record);data['eta']*=2
        elif kind=='leaf':next(r for r in bad['rows'] if r['kind']=='bounded')['partial_upper']='0'
        elif kind=='dropped_leaf':bad['rows'].pop()
        elif kind=='split':
            split=next(r for r in bad['rows'] if r['kind']=='split')
            split['midpoint']=str(F(split['midpoint'])+F(1,7))
        else:bad['global_recovery_proved']=True
        assert not gate.verify(data,bad);tests.append(kind)
    result=dict(status='PASS_COMPLETE_THIRD256_V5',certificate_sha256=gate.sha(path),
        gate_source_sha256=gate.sha(gate.__file__),kernel_source_sha256=gate.sha(gate.kernel.__file__),
        controls_source_sha256=gate.sha(__file__),independent_AD_control_points_sha256=gate.sha(rows_path),
        independent_interval_AD_partial_checks=checks,serialized_complete_arithmetic_replay=True,
        precision_bits=proof['bits'],visited_nodes=proof['visited_nodes'],bounded_leaves=proof['bounded_leaves'],
        impossible_leaves=proof['impossible_leaves'],pending_cells=0,uniform_partial_upper=proof['uniform_partial_upper'],
        tampering_rejected=tests,original_native_prior_and_generic_output_strip_preserved=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    out=HERE/'third_partial_upper_256_v5_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
