"""Independent interval-AD controls for the alternate first-face lower."""
from fractions import Fraction as F
from pathlib import Path
import json,hashlib,time
import first_partial_lower_Q0 as kernel
import first_partial_lower_Q2 as q2
from check_later_partial_lower_v1 import differentiated_forward
from native_direction_caps import ROOT,HERE,plain


def main():
    output=HERE/'first_partial_lower_Q0_controls.json'
    if output.exists():raise FileExistsError(output)
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());R=kernel.foundations(record)['output_radius'];domain=kernel.rays.domain(96);I=kernel.DyadicContext(192).interval
    fixture=HERE/'later_partial_upper_v2_controls.json';checks=[]
    for point in json.loads(fixture.read_text())['rows']:
        z=list(map(F,point['air_point']));geometry=list(map(F,point['geometry']))
        stages=[kernel.old.stage(I(z[j]),I(z[j+1]),I(z[j+4]),floor,gain,vertical) for j,(floor,gain,vertical) in enumerate(zip((F(3,10),F(1,6),F(2,5)),(F(41,40),F(16,15),F(6,5)),(F(3,5),F(7,25),F(7,20))))]
        direct=differentiated_forward(I(z[0]),[row['s'] for row in stages],[I(n) for n in z[4:]],geometry,0)
        assert -R<direct.x.lower<=direct.x.upper<R
        Q0=I(geometry[0])+6*I(z[0])/(1-I(z[0])*I(z[0])).sqrt()+3*stages[0]['glass']
        for delta in (F(1,100000),F(1,200)):
            box=tuple((max(a,v-delta),min(b,v+delta)) for v,(a,b) in zip(z,domain));result=kernel.enclosure(box,R,bits=96,target=F(1))
            assert result['kind'] in ('proved_lower','unresolved') and result['derivative_lower']<=direct.d.lower
            for actual,(lo,hi) in zip((Q0,I(geometry[1]),I(geometry[2])),result['contracted_geometry']):assert lo<=actual.lower<=actual.upper<=hi
            checks.append(dict(derivative_lower=result['derivative_lower'],independent_derivative=(direct.d.lower,direct.d.upper)))
    assert len(checks)==48
    report=dict(status='PASS',independent_192bit_AD_points=24,interval_geometry_and_lower_checks=48,rows=checks,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(kernel.__file__),Path(q2.__file__))},
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        any_uniform_lower_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-start)
    output.write_text(json.dumps(plain(report),indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
