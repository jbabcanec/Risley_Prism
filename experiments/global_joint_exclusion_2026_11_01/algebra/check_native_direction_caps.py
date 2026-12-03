"""Exact source-bound checks; no observations, candidate or truth are read."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import time
import native_direction_caps as m


def main():
    started=time.perf_counter();proof=m.derive();assert m.verify(proof)
    fine=m.derive(bits=192)
    assert fine['first']['endpoint_outgoing_interval'][1]<F(4,5)
    assert fine['second']['critical_face_sine_interval'][0]>F(1,8)
    assert fine['second']['derived_outgoing_horizontal_abs']<F(124,125)
    # Exact polynomial identities underlying the critical monotonicity and
    # endpoint formula, checked on a deterministic rational parameter grid.
    identities=0
    for x in (F(-4,5),F(-1,3),F(0),F(1,3),F(4,5)):
        for n in (F(13,10),F(3,2),F(1801,1000)):
            assert (n*n-x*x)-x*x*(n*n-1)==n*n*(1-x*x)>0
            assert n*n>1+x*x
            I=m.DyadicContext(128).interval
            B=I(n*n-x*x).sqrt();K=I(n*n-1).sqrt()
            s=(B-I(x)*K)/I(n*n);c=(B*K+I(x))/I(n*n)
            assert s.lower>0 and c.lower>0
            q=I(x)*c+B*s;D=B*c-I(x)*s
            assert q.lower<=1<=q.upper
            assert (D*D).lower<=n*n-1<=(D*D).upper
            assert s.lower>=proof['second']['critical_face_sine_interval'][0]
            identities+=1
    rejected=[]
    for name in ('horizontal_cap','vertical_cap','exit_root','prior','source','bits'):
        bad=deepcopy(proof)
        if name=='horizontal_cap':bad['first']['strict_outgoing_abs_cap']=F(3,4)
        elif name=='vertical_cap':bad['second']['strict_outgoing_vertical_lower']=F(1,6)
        elif name=='exit_root':bad['second']['normal_exit_root_lower']=F(1,8)
        elif name=='prior':bad['original_prior']=bad['original_prior'][:-1]
        elif name=='source':bad['source_hashes']['invented']='0'*64
        else:bad['bits']=32
        assert not m.verify(bad);rejected.append(name)
    assert m.clip_caps(proof)==(None,F(4,5),F(124,125),None)
    out=m.HERE/'native_direction_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert m.verify(json.loads(out.read_text()))
    report=dict(status='pass',source_hashes=proof['source_hashes'],
        certificate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,finer192_bit_replay=True,
        critical_identity_grid_controls=identities,tampering_rejected=rejected,
        first_horizontal_upper=float(proof['first']['endpoint_outgoing_interval'][1]),
        first_whole_rectangle_forward_lower=float(proof['first']['whole_rectangle_forward_lower']),
        second_vertical_lower=float(proof['second']['critical_face_sine_interval'][0]),
        second_horizontal_upper=float(proof['second']['derived_outgoing_horizontal_abs']),
        rational_prefix_caps=('4/5','124/125'),
        normal_second_exit_root_lower_claimed='0',
        optical_records_read=0,candidate_read=False,truth_read=False,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    target=m.HERE/'native_direction_controls.json'
    if target.exists():raise FileExistsError(target)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
