"""Independent addition-law, phase-identity and provenance controls."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from functools import lru_cache
from itertools import product
import hashlib,json,random,tempfile,time
import normalized_temporal_native_graph as model
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.algebraic_graph import Polynomial as P
HERE=Path(__file__).resolve().parent;ROOT=model.ROOT


def algebra():
    a,c0,s0,cd,sd=[P.variable(j) for j in range(5)]
    sx=a*(c0*cd-s0*sd);sy=a*(s0*cd+c0*sd)
    tests=(sx-((a*c0)*cd-(a*s0)*sd),sy-((a*c0)*sd+(a*s0)*cd),
        sx*sx+sy*sy-a*a-a*a*((c0*c0+s0*s0-1)*(cd*cd+sd*sd)+(cd*cd+sd*sd-1)))
    assert all(not r.terms for r in tests)
    return len(tests)


def phases(query):
    rows={r['name']:r for r in query['definitions']}
    symbols={name:P.variable(j) for j,name in enumerate(model.NATIVE_NAMES)}
    symbols.update(pi_aux=P.variable(18),degree_aux=P.variable(19))
    @lru_cache(None)
    def poly(name):
        if name in symbols:return symbols[name]
        if name not in rows:
            return P.constant(-F(name[3:-1]) if name.startswith('(- ') else F(name))
        row=rows[name];args=[poly(c) for c in row['children']]
        if row['op']=='+':return sum(args,P.constant(0))
        if row['op']=='-':return args[0]-args[1]
        if row['op']=='*':
            result=P.constant(1)
            for a in args:result=result*a
            return result
        raise ValueError('A non-polynomial phase expression was substituted')
    for row in query['rotor_bindings']:
        anchor_product=rows[row['anchor_x']]
        assert anchor_product['op']=='*'
        anchor_cosine=rows[anchor_product['children'][1]]
        assert anchor_cosine['op']=='cos'
        initial_phase=anchor_cosine['children'][0]
        assert not (poly(row['phase'])-poly(row['delta'])-poly(initial_phase)).terms
        expected=P.variable(row['prism'])*P.variable(18)*F(row['sample'],10)
        assert not (poly(row['delta'])-expected).terms
    return len(query['rotor_bindings'])


def trigonometry(candidate):
    ctx=DyadicContext(192);rng=random.Random(20261103);tests=[]
    for n,ax,ay,k in product((F(-7,2),F(0),F(7,2)),(F(-18),F(0),F(18)),(F(-18),F(0),F(18)),(0,1,199)):
        tests.append((n,ax,ay,k))
    tests.extend((F(rng.randrange(-3500,3501),1000),F(rng.randrange(-18000,18001),1000),
        F(rng.randrange(-18000,18001),1000),rng.randrange(200)) for _ in range(256))
    tests.extend((F(candidate[j]),F(candidate[3+j]),F(candidate[6+j]),k) for k in range(200) for j in range(3))
    widest=F(0)
    for n,ax,ay,k in tests:
        amp=ctx.sincos_turns(ax/360)[0];s0,c0=ctx.sincos_turns(ay/360)
        sd,cd=ctx.sincos_turns(n*F(k,20));sn,co=ctx.sincos_turns(n*F(k,20)+ay/360)
        sx,sy=amp*co,amp*sn;x0,y0=amp*c0,amp*s0
        for residual in (sx-(x0*cd-y0*sd),sy-(x0*sd+y0*cd),sx*sx+sy*sy-amp*amp):
            assert residual.lower<=0<=residual.upper
            widest=max(widest,residual.width)
    return dict(exact_precision_bits=192,point_cases=len(tests),identities_per_point=3,
        maximum_residual_interval_width=str(widest),candidate_used_only_as_retained_point=True)


def main():
    start=time.perf_counter();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    record=json.loads((discovery/'record.json').read_text());candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
    graph=HERE/'normalized_temporal/graph_12_matched.tsv';metadata=json.loads(graph.with_suffix('.json').read_text())
    assert model.verify(graph)
    assert graph.read_text().splitlines()[:20]==(HERE/'normalized/graph_12_v3.tsv').read_text().splitlines()[:20]
    query=model.build(record,candidate,metadata['indices']);identity_count=algebra();phase_count=phases(query)
    trig=trigonometry(candidate);rejected=[];original=graph.read_bytes()
    with tempfile.TemporaryDirectory(prefix='temporal_rotor_controls_') as temporary:
        target=Path(temporary)/'graph.tsv'
        for case in ('wrong_delta','wrong_anchor','changed_rotor_bytes','wrong_prior_claim','global_promotion','changed_source'):
            bad=deepcopy(metadata);data=original
            if case=='wrong_delta':bad['rotor_bindings'][1]['delta']='0'
            elif case=='wrong_anchor':bad['rotor_bindings'][1]['anchor_x']=bad['rotor_bindings'][1]['anchor_y']
            elif case=='changed_rotor_bytes':data=original+b'\n'
            elif case=='wrong_prior_claim':bad['original_prior_unchanged']=False
            elif case=='global_promotion':bad['global_recovery_proved']=True
            else:bad['source_hashes'][next(iter(bad['source_hashes']))]='0'*64
            target.write_bytes(data);target.with_suffix('.json').write_text(json.dumps(bad))
            assert not model.verify(target),case;rejected.append(case)
    result=dict(status='PASS',source_sha256=model.sha(Path(model.__file__)),graph_sha256=model.sha(graph),
        control_source_sha256=model.sha(Path(__file__)),exact_rotation_polynomial_identities=identity_count,
        exact_serialized_phase_polynomial_identities=phase_count,trigonometric_controls=trig,
        original18_prior_and_target_headers_identical=True,tampering_rejected=rejected,
        mathematical_scope='Cosine/sine addition and unit-circle identities for the original native rotor; no additional calibration or phase restriction',
        global_recovery_proved=False,seconds=time.perf_counter()-start)
    out=HERE/'normalized_temporal/controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
