"""Symbolic and independent interval-AD controls for first Qbar2 support."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import sympy as sp
import first_partial_lower_Q2 as kernel
from check_later_partial_lower_v1 import differentiated_forward
from native_direction_caps import ROOT,HERE,plain

def main():
    start=time.perf_counter()
    A1,A2,A3,C1,T1,T2,T3,J32,J3,K32,K3,KR,R3,factor,Q0,g,d,g2,g3=sp.symbols(
        'A1 A2 A3 C1 T1 T2 T3 J32 J3 K32 K3 KR R3 factor Q0 g d g2 g3',nonzero=True)
    M=A1*J32-K32*C1;Lg=K32+J32*T1+K3+J3*T2
    original=M*Q0+Lg*g+factor*d+3*J32*g2+3*J3*g3+KR+R3
    Q2=A1*A2*Q0+A2*g*T1+3*A2*g2
    B=K32*C1/A1;H=(J32-B)/A2;G=K32+B*T1+K3+J3*T2
    constant=3*B*g2+3*J3*g3+KR+R3
    current=H*Q2+G*g+factor*d+constant
    assert sp.cancel(original-current)==0
    Y=A3*Q2+A3*T2*g+T3*d+3*A3*g3
    rho=H/A3
    reduced=(K32+B*T1+K3+(J3-H)*T2)*g+(factor-rho*T3)*d+3*B*g2+3*(J3-H)*g3+KR+R3+rho*Y
    assert sp.cancel(current-reduced)==0
    rho=factor/T3
    reduced=(H-rho*A3)*Q2+(K32+B*T1+K3+(J3-rho*A3)*T2)*g+3*B*g2+3*(J3-rho*A3)*g3+KR+R3+rho*Y
    assert sp.cancel(current-reduced)==0
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());basis=kernel.raw_foundations(record)
    R=basis['output_radius'];domain=kernel.rays.domain(96)
    I=kernel.DyadicContext(192).interval
    fixture_path=HERE/'later_partial_upper_v2_controls.json'
    rows=[]
    for fixture in json.loads(fixture_path.read_text())['rows']:
        z=list(map(F,fixture['air_point']));geom=list(map(F,fixture['geometry']))
        stages=[kernel.old.old.stage(I(z[j]),I(z[j+1]),I(z[j+4]),floor,gain,vertical) for j,(floor,gain,vertical) in enumerate(zip(
            (F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        direct=differentiated_forward(I(z[0]),[r['s'] for r in stages],[I(n) for n in z[4:]],geom,0)
        assert -R<direct.x.lower<=direct.x.upper<R
        source,gap,screen=map(I,geom);T0=I(z[0])/(1-I(z[0])*I(z[0])).sqrt()
        Q1actual=stages[0]['A']*(source+6*T0+3*stages[0]['glass'])
        Q2actual=stages[1]['A']*(Q1actual+gap*stages[0]['T']+3*stages[1]['glass'])
        for delta in (F(1,100000),F(1,200)):
            box=tuple((max(a,v-delta),min(b,v+delta)) for v,(a,b) in zip(z,domain))
            result=kernel.raw_enclosure(box,R,bits=96,target=F(1))
            assert result['kind'] in ('proved_lower','unresolved')
            assert result['derivative_lower']<=direct.d.lower
            for actual,(lo,hi) in zip((Q2actual,gap,screen),result['contracted_geometry']):
                assert lo<=actual.lower<=actual.upper<=hi
            rows.append(dict(box=box,lower=result['derivative_lower'],direct_derivative=(direct.d.lower,direct.d.upper),Qbar2_geometry_retained=True))
    assert len(rows)==48
    report=dict(status='PASS',exact_symbolic_identities=3,independent_192bit_AD_points=24,
        interval_box_and_geometry_controls=48,record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(kernel.__file__))},
        rows=rows,seconds=time.perf_counter()-start,global_recovery_proved=False)
    output=HERE/'first_partial_lower_Q2_controls.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(plain(report),indent=2)+'\n')
    print(json.dumps(plain({k:v for k,v in report.items() if k!='rows'})),flush=True)

if __name__=='__main__':main()
