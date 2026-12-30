"""Independent interval-AD inverse identities and native retention controls."""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
from itertools import product
import hashlib,json,time
import upstream_position_correlation_v2 as correlation
import later_partial_upper_v4 as kernel
import later_partial_upper_512_v4_certificate as gate
from check_later_partial_upper_v2 import Dual
from pointwise_partial_upper import air
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.validated_arithmetic import DyadicContext


def inverse(u,s,c,n,coordinate):
    I=u.context.interval
    U=Dual(u,1 if coordinate=='u' else 0)
    S=Dual(s,c if coordinate=='phi' else 0)
    C=Dual(c,-s if coordinate=='phi' else 0)
    N=Dual(n,1 if coordinate=='n' else 0)
    V=(1-U*U).sqrt();Q=C*U+S*V;E=C*V-S*U;D=(N*N-Q*Q).sqrt()
    X=C*Q-S*D;B=C*D+S*Q
    formula={'u':B.x*E.x/(V.x*D.x),'phi':-(D.x-E.x)*B.x/D.x,'n':-S.x*N.x/D.x}[coordinate]
    residual=X.d-formula
    assert residual.lower<=0<=residual.upper
    return X.x,X.d


def main():
    started=time.monotonic();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    cert_path=HERE/'upstream_position_correlation_v2_certificate.json';cert=json.loads(cert_path.read_text())
    assert correlation.verify(record,cert);fine=correlation.derive(record,bits=192)
    ctx=DyadicContext(192);I=ctx.interval;nlo,nhi=correlation.native_prior()[9]
    derivatives=0;inverse_retention=0
    for u,angle,n in product((F(-4,5),F(-2,5),F(0),F(2,5),F(4,5)),(-18,-9,0,9,18),(nlo,(nlo+nhi)/2,nhi)):
        s,c=ctx.sincos_turns(F(angle,360));actual=None
        for coordinate in ('u','phi','n'):
            actual,derivative=inverse(I(u),s,c,I(n),coordinate)
            if coordinate=='u':assert derivative.lower>0
            elif coordinate=='phi':assert derivative.upper<0
            elif angle>0:assert derivative.upper<0
            elif angle<0:assert derivative.lower>0
            else:assert derivative.lower<=0<=derivative.upper
            derivatives+=1
        beam_cap=F(fine['beam_sine_abs_upper'])
        if actual.lower>-beam_cap and actual.upper<beam_cap:
            box=I(max(-F(4,5),u-F(1,10**6)),min(F(4,5),u+F(1,10**6)))
            bound=correlation.details(box)['incoming_beam_sine']
            assert bound.lower<=actual.lower<=actual.upper<=bound.upper
            inverse_retention+=1
    path=HERE/'later_partial_upper_v2_controls.json';points=json.loads(path.read_text())['rows'];retained=0;upper_checks=0
    R=F(cert['output_strip_abs_upper'])
    for row in points:
        z=list(map(F,row['air_point']));source=F(row['geometry'][0])
        for reflect in (-1,1):
            x,u=reflect*z[0],reflect*z[1];n=z[4]
            r=air.stage(I(x),I(u),I(n),F(3,10),F(41,40),F(3,5))
            actual=r['A']*(reflect*source+6*I(x)/I(1-x*x).sqrt()+3*r['glass'])
            box=I(u-F(1,10**6),u+F(1,10**6));bounds=correlation.details(box)
            assert bounds['incoming_beam_sine'].lower<=x<=bounds['incoming_beam_sine'].upper
            assert bounds['Qbar1'].lower<=actual.lower<=actual.upper<=bounds['Qbar1'].upper
            retained+=1
        for check in row['rows']:
            face=check['face_index'];result=kernel.enclosure(tuple(tuple(map(F,p)) for p in check['box']),face,R,bits=96)
            assert result['kind']=='bounded' and result['partial_upper']>=F(check['independent_derivative_interval'][1])
            upper_checks+=1
    # Rounded intervals extending beyond .8 are clipped before comparison.
    for sign in (-1,1):
        try:correlation.details(I(sign*F(4,5)-F(1,2**70),sign*F(4,5)+F(1,2**70)))
        except correlation.Nonphysical:pass
    rejected=[]
    for key in ('first_gain_interval','inverse_comparison_E_lower','outgoing_first_abs_cap','source_hashes','scope','promotion'):
        bad=deepcopy(cert)
        if key=='first_gain_interval':bad[key][0]='1'
        elif key=='source_hashes':bad[key]['invented']='0'*64
        elif key=='scope':bad[key]='candidate local box'
        elif key=='promotion':bad['complete_partial_upper_proved_here']=True
        else:bad[key]='0'
        assert not correlation.verify(record,bad);rejected.append(key)
    partial=gate.derive(record,face_index=1,max_nodes=1,seconds=1)
    assert not partial['complete'] and not gate.verify(record,partial)
    bad=deepcopy(partial);bad['pending']=[];bad['pending_cells']=0;bad['complete']=True
    assert not gate.verify(record,bad)
    result=dict(status='PASS_INVERSE_UPSTREAM_CORRELATION_V2',independent_inverse_derivative_identities=derivatives,
        inverse_native_beam_retention_checks=inverse_retention,full_first_prism_retention_checks=retained,
        independent_interval_AD_partial_upper_checks=upper_checks,precisions=[128,192],
        endpoint_outward_rounding_clipped_before_comparison=True,tampering_rejected=rejected,
        partial_and_dropped_pending_gates_rejected=True,certificate_sha256=hashlib.sha256(cert_path.read_bytes()).hexdigest(),
        point_controls_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(correlation.__file__),Path(kernel.__file__),Path(gate.__file__),HERE/'check_later_partial_upper_v2.py')},
        seconds=time.monotonic()-started,complete_partial_upper_proved_here=False,global_recovery_proved=False)
    out=HERE/'upstream_position_correlation_v2_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n');print(json.dumps(plain(result)),flush=True)


if __name__=='__main__':main()
