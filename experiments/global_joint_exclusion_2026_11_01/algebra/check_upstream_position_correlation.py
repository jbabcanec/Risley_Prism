"""Exact full-prism retention controls and a rejected relaxed512 obstruction."""
from fractions import Fraction as F
from copy import deepcopy
from pathlib import Path
import hashlib,json,time
import upstream_position_correlation as correlation
from check_later_partial_upper_v2 import Dual
from pointwise_partial_upper import air
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.validated_arithmetic import DyadicContext


def two_prisms(initial,faces,indices,Q,gap,distance):
    I=initial.context.interval;x=Dual(initial);g=Dual(I(gap));d=Dual(I(distance))
    P=Dual(I(Q))+g*x/(1-x*x).sqrt()
    for j,(face,n) in enumerate(zip(faces,indices)):
        s=Dual(face,1 if j==0 else 0);c=(1-s*s).sqrt();n=Dual(I(n));B=(n*n-x*x).sqrt()
        q=c*x+s*B;E=(1-q*q).sqrt();u=c*q-s*E;v=s*q+c*E;m=s/c;T=u/v;tg=x/B
        A=(1-m*T)/(1-m*tg);P=A*(P+3*tg)+(g if j==0 else d)*T;x=u
    return P


if __name__=='__main__':
    started=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    cert_path=HERE/'upstream_position_correlation_certificate.json';certificate=json.loads(cert_path.read_text())
    assert correlation.verify(record,certificate);fine=correlation.derive(record,bits=192)
    I=DyadicContext(192).interval
    prior_controls_path=HERE/'later_partial_upper_v2_controls.json';points=json.loads(prior_controls_path.read_text())['rows'];retained=0
    for row in points:
        z=list(map(F,row['air_point']));source=F(row['geometry'][0])
        for reflect in (-1,1):
            x,u=reflect*z[0],reflect*z[1];n=z[4]
            r=air.stage(I(x),I(u),I(n),F(3,10),F(41,40),F(3,5))
            actual=r['A']*(reflect*source+6*I(x)/I(1-x*x).sqrt()+3*r['glass'])
            box=I(u-F(1,10**6),u+F(1,10**6));bounds=correlation.details(box)
            assert bounds['incoming_beam_sine'].lower<=x<=bounds['incoming_beam_sine'].upper
            assert bounds['Qbar1'].lower<=actual.lower<=actual.upper<=bounds['Qbar1'].upper
            identity=I(u-x)-r['s']*(r['D']-r['E']);assert identity.lower<=0<=identity.upper
            retained+=1
    # This certifies an obstruction to the old independent-Q outer chart,
    # while explicitly verifying that it cannot satisfy the new upstream cut.
    numerical_path=HERE/'second_upper_pending_lp_probe.json';best=json.loads(numerical_path.read_text())['largest_found']
    x,u,v,n,N=map(F,best['air_point']);Q=-F(181,20);gap=F(best['upstream_Q_gap_screen'][1])-F(1,10**6);distance=F(50)
    a=air.stage(I(x),I(u),I(n),F(1,6),F(16,15),F(7,25));b=air.stage(I(u),I(v),I(N),F(2,5),F(6,5),F(7,20))
    output=two_prisms(I(x),(a['s'],b['s']),(n,N),Q,gap,distance);radius=F(certificate['output_strip_abs_upper'])
    assert output.x.lower>-radius and output.x.upper<radius and output.d.lower>512
    qbound=correlation.enclosure(I(x));assert qbound.lower>Q
    obstruction=dict(air_point=(x,u,v,n,N),independent_Q_gap_screen=(Q,gap,distance),
        exact_output_interval=(output.x.lower,output.x.upper),exact_partial_interval=(output.d.lower,output.d.upper),
        new_correlated_Q_interval=(qbound.lower,qbound.upper),
        exceeds512_in_old_independent_Q_relaxation=True,new_upstream_correlation_rejects_point=True,
        original_native_counterexample_claimed=False)
    rejected=[]
    for key in ('first_gain_interval','first_horizontal_increment_abs_upper','source_hashes','scope','promotion'):
        bad=deepcopy(certificate)
        if key=='first_gain_interval':bad[key][0]='1'
        elif key=='first_horizontal_increment_abs_upper':bad[key]='0'
        elif key=='source_hashes':bad[key]['invented']='0'*64
        elif key=='scope':bad[key]='candidate local box'
        else:bad['complete_partial_upper_proved_here']=True
        assert not correlation.verify(record,bad);rejected.append(key)
    result=dict(status='PASS_UPSTREAM_POSITION_CORRELATION',physical_first_prism_retention_checks=retained,
        reflection_branches_tested=[-1,1],independent_precisions=[128,192],
        obstruction=obstruction,tampering_rejected=rejected,
        certificate_sha256=hashlib.sha256(cert_path.read_bytes()).hexdigest(),
        point_controls_sha256=hashlib.sha256(prior_controls_path.read_bytes()).hexdigest(),
        numerical_proposal_sha256=hashlib.sha256(numerical_path.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(correlation.__file__),HERE/'check_later_partial_upper_v2.py')},
        seconds=time.perf_counter()-started,complete_partial_upper_proved_here=False,global_recovery_proved=False)
    out=HERE/'upstream_position_correlation_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],retention_checks=retained,
        exact_relaxed_partial_lower=float(output.d.lower),exact_relaxed_output_upper=float(output.x.upper),
        correlated_Q_lower=float(qbound.lower),seconds=result['seconds'])),flush=True)
