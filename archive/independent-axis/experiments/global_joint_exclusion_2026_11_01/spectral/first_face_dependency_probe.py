"""Isolated interval-dependency probe; no complete proof is emitted.

The inherited stage has u_x=v*D/(B*E)=1/A and
J=A*A_x*v**3. With kappa=n**2-1, B=c*D+s*q and v=c*E+s*q,

 J=-s*kappa*(q**2*v/D**3+c/(D*(D+E))).

Every factor in parentheses is nonnegative on the physical closure. This
form avoids subtracting two uncertain positive expressions. The audited
stage gain caps also restrict A and the equivalent expression for K.
Only this process replaces the imported stage function; no source is edited.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys,time

HERE=Path(__file__).resolve().parent
ALGEBRA=HERE.parent/'algebra'
sys.path.insert(0,str(ALGEBRA))
import first_face_monotonicity as base
import native_stage_gain_caps as gains

original_stage=base.stage
square=base.square
intersect=base.intersect


def sharpened_stage(x,s,n,cap):
    r=original_stage(x,s,n,cap)
    I=x.context.interval
    c=(1-square(s)).sqrt();B=r['B']
    q=intersect(c*x+s*B,I(-1,1))
    E=(1-square(q)).sqrt();D=(square(n)-square(q)).sqrt()
    W=(square(n)-1)*(square(q)*r['v']/(D*D*D)+c/(D*(D+E)))
    W=intersect(W,I(0,(B/D).upper))
    r['J']=intersect(r['J'],-s*W)
    gain={F(4,5):F(41,40),F(124,125):F(16,15),F(1):F(6,5)}[cap]
    if r['A'] is not None:r['A']=intersect(r['A'],I(0,gain))
    vin=(1-square(x)).sqrt()
    r['K']=intersect(r['K'],I(0,gain*gain)*r['v']*r['v']*r['v']/(vin*vin*vin))
    return r


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    paths=(Path(__file__),Path(base.__file__),Path(gains.__file__))
    hashes={str(p.relative_to(HERE.parents[2])):sha(p) for p in paths}
    foundation=gains.derive(bits=128)
    if gains.gain_caps(foundation)!=(F(41,40),F(16,15),F(6,5)):
        raise ValueError('Unexpected stage-gain theorem')
    saved_baseline=json.loads(Path(base.__file__).with_suffix('.probe.json').read_text())
    if (saved_baseline['bits'],saved_baseline['node_limit'])!=(96,20000):
        raise ValueError('Matched 96-bit/20000-node saved baseline required')
    start=time.perf_counter()
    base.stage=sharpened_stage
    try:result=base.probe(bits=96,node_limit=20000)
    finally:base.stage=original_stage
    if any(sha(p)!=hashes[str(p.relative_to(HERE.parents[2]))] for p in paths):
        raise ValueError('Source changed during probe')
    report=dict(status='isolated_dependency_probe',source_hashes=hashes,
        saved_baseline=deepcopy(saved_baseline),saved_baseline_hash_at_read=sha(Path(base.__file__).with_suffix('.probe.json')),
        baseline_execution_source_hash_not_recorded=True,
        stage_gain_certificate_binding=gains.digest(foundation),
        sharpened=result,wall_seconds=time.perf_counter()-start,
        exact_positive_J_factor_used=True,known_stage_gains_used=True,
        process_local_adapter_only=True,complete_certificate_emitted=False,
        global_monotonicity_proved=False,temporal_order_disjunction_proved=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
