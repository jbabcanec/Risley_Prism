"""Independent AD and exact algebra for the positive H-to-native conversion."""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,time
import sympy as sp
import first_partial_lower_scaled10_v2 as kernel
from check_later_partial_lower_v1 import differentiated_forward
from native_direction_caps import ROOT,HERE,plain


def identity():
    A1,A2,A3,v1,v2,v3,J2,J3,R2,R3,C1,Q0,T1,T2,g,d,g2,g3,F0=sp.symbols('A1 A2 A3 v1 v2 v3 J2 J3 R2 R3 C1 Q0 T1 T2 g d g2 g3 F0')
    K2=A2**2*v2**3/v1**3;K3=A3**2*v3**3/v2**3
    H1=g-C1*Q0;P1=A1*Q0+g*T1;H2=K2*H1+J2*(P1+3*g2)+R2+g;P2=A2*(P1+3*g2)+g*T2
    H3=K3*H2+J3*(P2+3*g3)+R3+d;factor=F0/(A2*A3*v3**3)
    fK32=F0*A2*A3/v1**3;fK3=F0*A3/(A2*v2**3)
    fJ32=F0*(A3*J2/(A2*v2**3)+J3/(A3*v3**3));fJ3=F0*J3/(A2*A3*v3**3)
    W=(A1*fJ32-fK32*C1)*Q0+(fK32+fJ32*T1+fK3+fJ3*T2)*g+factor*d+3*fJ32*g2+fK3*R2+3*fJ3*g3+factor*R3
    remainder=sp.cancel(factor*H3-W)
    if remainder!=0:raise ArithmeticError('Scaled first-face identity failed')
    if F(3,5)*F(3,10)/(F(16,15)*F(6,5))!=F(9,64):raise ArithmeticError('Scale floor arithmetic failed')
    return str(remainder)


def main():
    out=HERE/'first_partial_lower_scaled10_v2_controls.json'
    if out.exists():raise FileExistsError(out)
    start=time.perf_counter();symbolic=identity();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());R=kernel.foundations(record)['output_strip_abs_upper'];I=kernel.q2.DyadicContext(192).interval
    domain=kernel.rays.domain(96);fixture=HERE/'later_partial_upper_v2_controls.json';rows=[];identities=0
    for point in json.loads(fixture.read_text())['rows']:
        z=list(map(F,point['air_point']));geometry=list(map(F,point['geometry']))
        r=[kernel.q2.old.old.stage(I(z[j]),I(z[j+1]),I(z[j+4]),floor,gain,vertical) for j,(floor,gain,vertical) in enumerate(zip(
            (F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        direct=differentiated_forward(I(z[0]),[s['s'] for s in r],[I(v) for v in z[4:]],geometry,0)
        if not -R<direct.x.lower<=direct.x.upper<R:raise ValueError('Fixture outside qualified output strip')
        source,gap,screen=map(I,geometry);Q0=source+6*I(z[0])/(1-I(z[0])*I(z[0])).sqrt()+3*r[0]['glass']
        H=gap-r[0]['C']*Q0;P=r[0]['A']*Q0+gap*r[0]['T']
        for j in (1,2):
            H=r[j]['K']*H+r[j]['J']*(P+3*r[j]['glass'])+r[j]['R']+(screen if j==2 else gap)
            P=r[j]['A']*(P+3*r[j]['glass'])+(screen if j==2 else gap)*r[j]['T']
        factor=r[0]['v']*(r[0]['D']-r[0]['E'])/(r[0]['c']*r[0]['E']*r[1]['A']*r[2]['A']*r[2]['v']*r[2]['v']*r[2]['v'])
        residual=direct.d-factor*H
        if not residual.lower<=0<=residual.upper or residual.upper-residual.lower>F(1,10**35):raise ArithmeticError('Independent 192-bit forward AD identity failed')
        identities+=1
        for delta in (F(1,100000),F(1,200)):
            cell=tuple((max(a,v-delta),min(b,v+delta)) for v,(a,b) in zip(z,domain));value=kernel.scaled.scaled_enclosure(cell,bits=96)
            improved_factor=kernel.positive_scale(cell,bits=96).lower
            if value['kind']=='bounded':
                value['positive_scale_lower']=max(value['positive_scale_lower'],improved_factor)
                value['partial_lower']=value['positive_scale_lower']*value['scaled_derivative_lower']
            if value['kind']=='nonphysical':raise ValueError('Independent physical fixture excluded')
            if value['kind']=='bounded':
                if value['partial_lower']>direct.d.lower or value['positive_scale_lower']>factor.lower:raise ArithmeticError('Scaled lower exceeds independently checked point')
                rows.append(dict(partial_lower=value['partial_lower'],scale_lower=value['positive_scale_lower'],independent_partial=(direct.d.lower,direct.d.upper)))
    if identities!=24 or len(rows)<24:raise ValueError('Insufficient positive conversion controls')
    result=dict(status='PASS',exact_transport_remainder=symbolic,independent_192bit_AD_identities=identities,
        interval_positive_scale_and_partial_checks=len(rows),uniform_scale_floor=F(9,64),rows=rows,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),kernel_sha256=hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        uniform_native_partial_lower_not_yet_proved=True,global_recovery_proved=False,seconds=time.perf_counter()-start)
    out.write_text(json.dumps(plain(result),indent=2)+'\n');print(json.dumps({k:plain(v) for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
