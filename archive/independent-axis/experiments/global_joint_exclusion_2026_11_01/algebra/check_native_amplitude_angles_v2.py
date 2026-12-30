"""Independent exact endpoint and continuous-angle controls for the inverse grid."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import hashlib,json,random,time
import numpy as np
import native_amplitude_angles_v2 as angles
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    started=time.perf_counter();proof_path=angles.HERE/'native_amplitude_angle_grid_v2.json';proof=json.loads(proof_path.read_text())
    assert angles.verify(proof);ctx=DyadicContext(192);rng=random.Random(20261101);tests=0
    for k,(lo,hi) in enumerate(proof['sine_integer_enclosures']):
        if k==0:
            assert (lo,hi)==(0,0) # exact identity sin(0)=0, not a rounded Taylor enclosure
            continue
        value=ctx.sincos_turns(F(k,128*360))[0]
        assert F(lo,angles.Q)<=value.lower<=value.upper<=F(hi,angles.Q)
    for _ in range(400):
        degree=F(rng.randrange(0,18000001),1000000);s=ctx.sincos_turns(degree/360)[0]
        l=s.lower*angles.Q;u=s.upper*angles.Q
        lo=max(0,l.numerator//l.denominator-rng.randrange(0,100000));hi=min(proof['sine_integer_enclosures'][-1][1],-((-u.numerator)//u.denominator)+rng.randrange(0,100000))
        a,b=angles.degree_indices([lo],[hi],proof)
        assert F(int(a[0]),128)<=degree<=F(int(b[0]),128);tests+=1
    for field in ('fixed_scale','degree_denominator','bits'):
        bad=deepcopy(proof);bad[field]+=1;assert not angles.verify(bad)
    bad=deepcopy(proof);bad['sine_integer_enclosures'][100][1]-=100;assert not angles.verify(bad)
    a,b=angles.degree_indices([0],[proof['sine_integer_enclosures'][-1][1]],proof);assert (int(a[0]),int(b[0]))==(0,2304)
    try:angles.degree_indices([0.1],[100.5],proof)
    except ValueError:pass
    else:raise AssertionError('Floating endpoints silently truncated')
    fake=deepcopy(proof);fake['sine_integer_enclosures'][100][1]-=100
    try:angles.degree_indices([1],[100],fake)
    except ValueError:pass
    else:raise AssertionError('Unverified modified grid accepted')
    result=dict(status='PASS',all_grid_entries_independently_checked_at_192bits=2305,continuous_non_grid_angles_retained=tests,
        negative_controls=6,original_closed_angle_prior_retained=True,
        source_hashes={str(p.relative_to(angles.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(angles.__file__))},
        grid_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),seconds=time.perf_counter()-started,global_recovery_proved=False)
    out=angles.HERE/'native_amplitude_angle_controls_v2.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
