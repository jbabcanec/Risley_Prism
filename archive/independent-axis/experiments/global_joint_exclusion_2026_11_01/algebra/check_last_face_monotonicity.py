"""Complete derivative-cover replay and corruption controls."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import last_face_monotonicity as m


def main():
    start=time.perf_counter();proof=m.derive();assert m.verify(proof)
    fine=m.derive(bits=192);assert fine['uniform_scaled_derivative_lower']>0
    rejected=[]
    for name in ('dropped_leaf','wrong_parent','wrong_derivative','wrong_Q','wrong_scope','wrong_source'):
        bad=deepcopy(proof)
        if name=='dropped_leaf':bad['cover_rows']=bad['cover_rows'][:-1]
        elif name=='wrong_parent':bad['cover_rows'][1]['cell']=bad['cover_rows'][0]['cell']
        elif name=='wrong_derivative':bad['uniform_scaled_derivative_lower']+=1
        elif name=='wrong_Q':bad['rounded_upstream_Q_abs_upper']=F(30)
        elif name=='wrong_scope':bad['earlier_face_partials_proved']=True
        else:bad['source_hashes']['invented']='0'*64
        assert not m.verify(bad);rejected.append(name)
    out=m.HERE/'last_face_monotonicity_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert m.verify(json.loads(out.read_text()))
    report=dict(status='pass',source_hashes=proof['source_hashes'],
        certificate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,finer192_bit_replay=True,tampering_rejected=rejected,
        visited_nodes=proof['visited_nodes'],partition=proof['partition'],
        upstream_Q_abs_upper=float(proof['upstream_Q_abs_upper']),
        maximum_subtracted_term_upper=float(proof['maximum_subtracted_term_upper']),
        uniform_scaled_derivative_lower=float(proof['uniform_scaled_derivative_lower']),
        last_face_partial_only=True,earlier_face_partials_proved=False,
        data_read=False,candidate_read=False,truth_read=False,global_recovery_proved=False,
        seconds=time.perf_counter()-start)
    target=m.HERE/'last_face_monotonicity_controls.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(m.plain(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(m.plain(report),indent=2),flush=True)


if __name__=='__main__':main()
