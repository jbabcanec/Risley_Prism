"""Independent second-partial identities, native AD and geometry controls."""
from fractions import Fraction as F
from pathlib import Path
import json,hashlib,time
import sympy as sp
import second_partial_Q2 as kernel
import second_partial_Q2_lower_certificate as gate
from check_later_partial_lower_v1 import differentiated_forward
from native_direction_caps import ROOT,HERE,plain
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    start=time.perf_counter()
    A2,A3,C2,T1,T2,T3,K,KK,KJ,KR,G2,G3,Q1,g,d=sp.symbols('A2 A3 C2 T1 T2 T3 K KK KJ KR G2 G3 Q1 g d',nonzero=True)
    Q2=A2*(Q1+g*T1+3*G2);H=KJ-KK*C2/A2;CQ=A2*KJ-KK*C2
    oldW=CQ*Q1+(KK+CQ*T1+KJ*T2)*g+K*d+3*CQ*G2+3*KJ*G3+KR
    newW=H*Q2+(KK+KJ*T2)*g+K*d+3*KJ*G3+KR
    assert sp.cancel(oldW-newW)==0
    Y=A3*Q2+A3*T2*g+T3*d+3*A3*G3;rho=H/A3
    reduced=KK*(1+C2*T2/A2)*g+(K-rho*T3)*d+3*KK*C2/A2*G3+KR+rho*Y
    assert sp.cancel(newW-reduced)==0
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());basis=gate.basis(record,1,96,F(10));R=basis['output_strip_abs_upper'];domain=basis['auxiliary_domain']
    I=DyadicContext(192).interval;rows=[]
    fixtures=json.loads((HERE/'later_partial_upper_v2_controls.json').read_text())['rows']
    for fixture in fixtures:
        z=list(map(F,fixture['air_point']));geom=list(map(F,fixture['geometry']))
        stages=[kernel.air.stage(I(z[j]),I(z[j+1]),I(z[j+4]),floor,gain,vertical) for j,(floor,gain,vertical) in enumerate(zip(
            (F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        direct=differentiated_forward(I(z[0]),[r['s'] for r in stages],[I(n) for n in z[4:]],geom,1)
        assert -R<direct.x.lower<=direct.x.upper<R
        source,gap,screen=map(I,geom);T0=I(z[0])/(1-I(z[0])*I(z[0])).sqrt()
        Q1actual=stages[0]['A']*(source+6*T0+3*stages[0]['glass'])
        Q2actual=stages[1]['A']*(Q1actual+gap*stages[0]['T']+3*stages[1]['glass'])
        point=(z[1],z[2],z[3],z[5],z[6])
        for delta in (F(1,100000),F(1,200)):
            box=tuple((max(a,v-delta),min(b,v+delta)) for v,(a,b) in zip(point,domain))
            result=kernel.enclosure(box,1,R,bits=96)
            assert result['kind']=='bounded'
            assert result['partial_lower']<=direct.d.lower<=direct.d.upper<=result['partial_upper']
            for actual,(lo,hi) in zip((Q2actual,gap,screen),result['contracted_geometry']):assert lo<=actual.lower<=actual.upper<=hi
            rows.append(dict(box=box,lower=result['partial_lower'],upper=result['partial_upper'],direct_derivative=(direct.d.lower,direct.d.upper),Qbar2_geometry_retained=True))
    assert len(rows)==48
    partial=gate.derive(record,1,F(10),bits=96,nodes=7,seconds=1)
    assert partial['pending_cells'] and not gate.verify(record,partial)
    report=dict(status='PASS',exact_symbolic_identities=2,independent_192bit_AD_points=24,interval_box_and_geometry_controls=48,
        incomplete_proof_rejected=True,record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(kernel.__file__),Path(gate.__file__))},
        rows=rows,seconds=time.perf_counter()-start,global_recovery_proved=False)
    out=HERE/'second_partial_Q2_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(report),indent=2)+'\n');print(json.dumps(plain({k:v for k,v in report.items() if k!='rows'})),flush=True)


if __name__=='__main__':main()
