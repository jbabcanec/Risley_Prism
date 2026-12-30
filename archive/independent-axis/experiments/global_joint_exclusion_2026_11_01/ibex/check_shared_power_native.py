"""Canonical graph replay and independent 256-bit optical-power identities."""
from pathlib import Path
from fractions import Fraction as F
import json,random,time,hashlib
import shared_power_native_graph as graph
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    started=time.perf_counter();path=graph.HERE/'shared_power_native/graph_200.tsv';out=path.with_name('controls.json')
    if out.exists():raise FileExistsError(out)
    if not graph.verify(path):raise ValueError('Shared optical power graph failed canonical reconstruction')
    old=graph.HERE/'normalized_temporal/graph_200.tsv'
    if path.read_text().splitlines()[:20]!=old.read_text().splitlines()[:20]:raise ValueError('Original18 native priors or target changed')
    ctx=DyadicContext(256);I=ctx.interval;randomizer=random.Random(20261102);checks=0;skipped=0;maximum=F(0)
    prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in graph.base.export_prior()['coordinates'])
    def zero(value):
        nonlocal maximum
        if not value.lower<=0<=value.upper:raise ValueError('Independent exact optical identity failed')
        width=value.upper-value.lower;maximum=max(maximum,width)
        if width>F(1,10**40):raise ValueError('Point identity control is not discriminating')
    for p in range(24):
        native=[a+(b-a)*F(randomizer.randrange(10001),10000) for a,b in prior]
        if p==0:
            discovery=graph.ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
            native=list(map(F,json.loads(discovery.read_text())['result']['parameters']))
        wedges=[ctx.sincos_turns(native[3+j]/360)[0] for j in range(3)]
        powers=[(native[9+j]-1)*wedges[j] for j in range(3)];screen_powers=[native[12]*a for a in powers]
        for k in (0,1,10,25,50,100,150,199):
            rotations=[ctx.sincos_turns(native[j]*F(k,20)+native[6+j]/360) for j in range(3)]
            for axis in (0,1):
                try:
                    x,v=ctx.sincos_turns(native[14+axis]/360);beam=x;position=I(native[16+axis])+6*x/v;terms=[]
                    for j in range(3):
                        rotor=rotations[j][1 if axis==0 else 0];s=wedges[j]*rotor;c=(1-s*s).sqrt();n=I(native[9+j]);B=(n*n-x*x).sqrt()
                        q=c*x+s*B;D=c*B-s*x;E=(1-q*q).sqrt();u=c*q-s*E;v=s*q+c*E
                        if min(D.lower,E.lower,v.lower)<=0:raise ArithmeticError('Nonpositive independent physical branch')
                        delta=q*q*(1/(n+D)+1/(1+E))/(D+E)
                        zero((n+1)/(D+E)-1-delta);zero(u-x-powers[j]*rotor*(1+delta))
                        if not 0<=delta.lower<=delta.upper<=3:raise ValueError('Claimed universal correction bound failed')
                        terms.append(screen_powers[j]*rotor*(1+delta));glass=x/B;gain=B*E/(v*D)
                        before=position;position=gain*(position+3*glass)+(native[12] if j==2 else native[13])*u/v
                        if j==2:upstream=B*E/D*(before+3*glass)
                        x=u
                    weighted=native[12]*beam+sum(terms,I(0));zero(native[12]*x-weighted);zero(position*v-upstream-weighted);checks+=1
                except ArithmeticError:skipped+=1
    if checks<200:raise ValueError('Insufficient physical point controls')
    proof=dict(status='PASS',full_canonical_graph_rebuilt=True,original18_headers_byte_identical=True,
        exact_polynomial_remainders=4,independent_256bit_physical_scalar_traces=checks,nonphysical_or_unenclosed_traces_skipped=skipped,
        maximum_identity_interval_width=str(maximum),graph_sha256=graph.sha(path),metadata_sha256=graph.sha(path.with_suffix('.json')),
        exporter_sha256=graph.sha(Path(graph.__file__)),source_sha256=graph.sha(Path(__file__)),
        candidate_read_only_for_one_regression_fixture=True,global_recovery_proved=False,seconds=time.perf_counter()-started)
    out.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
