"""Bounded, observation-only checks of rational exterior relaxations."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from risley_lattice import exterior_relaxation as relax
from risley_lattice import exact_real_backend as backend
from risley_lattice import exact_smt_graph as optical
from risley_lattice import exact_prior

HERE = Path(__file__).resolve().parent
RECORD = HERE.parent/'discovery/record.json'
CANDIDATE = HERE.parent/'discovery/candidate.json'


def write(name, value):
    (HERE/name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def read_inputs():
    record = json.loads(RECORD.read_text())
    candidate = json.loads(CANDIDATE.read_text())
    actual_hash = hashlib.sha256(RECORD.read_bytes()).hexdigest()
    assert actual_hash == 'da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    assert candidate['record_sha256'] == actual_hash
    assert record['model'] == 'independent_axis' and record['clock'] == 'ideal_k_over_20'
    y = [[F.from_float(float(v)) for v in pair] for pair in record['positions']]
    x = [F.from_float(float(v)) for v in candidate['result']['parameters']]
    return y,x,actual_hash,F(record['eta']),F(record['tolerance'])


def controls():
    y,x,h,eta,tau = read_inputs()
    checks = []
    for angle, exact in ((F(0),F(0)),(F(1,4),F(1)),(-F(1,4),-F(1))):
        lo,hi = relax.tangent_bounds(angle)
        assert lo <= exact <= hi and hi-lo <= F(1,2**48)
        checks.append(dict(test='known tangent enclosure',angle=str(angle),passed=True))
    for j in range(18):
        lo,hi = relax.native_bounds(j,x[j])
        reflected = relax.native_bounds(j,-x[j])
        assert reflected == (-hi,-lo)
    checks.append(dict(test='all18 transform reflection',passed=True))
    for cap in exact_prior.CAPS.values():
        lo,hi=relax.tangent_bounds(cap.angle_pi_fraction)
        assert cap.lower < lo < hi < cap.upper
        assert exact_prior.sturm_root_count(cap.polynomial,lo,hi)==1
        checks.append(dict(test='outward prior cap independently checked by exact Sturm count',cap=cap.name,passed=True))
    q = relax.build_relaxed_exterior_query(y,eta=eta,candidate=x,
        tolerance=tau,exterior_sample_indices=[0,1,2])
    assert len(q['native_exterior_sides']) == 36
    assert len(q['model_names']) == 18 and 'cap_' not in q['smt2']
    assert 'accuracy_window_tan' not in q['smt2']
    declarations = backend._commands(q['smt2'],'QF_NRA')
    assert len(declarations) == q['graph_audit']['declarations']
    for side in q['native_exterior_sides']:
        lo,hi = (F(*v) for v in side['transformed_threshold_enclosure'])
        threshold = F(*side['relaxed_strict_transformed_threshold'])
        assert threshold == (hi if side['direction']=='lower' else lo)
    checks.append(dict(test='all36 exterior predicates use sound inward thresholds',passed=True))
    checks.append(dict(test='all18 free, strict optical graph retained, no algebraic caps or angular constants',passed=True))
    old_backend=relax.backend.solve_smt2
    try:
        def unknown_backend(text,**options):
            assert options['logic']=='QF_NRA'
            return dict(status='unknown',reason='control resource limit')
        relax.backend.solve_smt2=unknown_backend
        result=relax.exclude_relaxed_exterior(y,eta=eta,candidate=x,tolerance=tau,
            exterior_sample_indices=[0,1],side=(0,'lower'))
        assert result['status']=='unresolved' and not result['global_recovery_proved']
        checks.append(dict(test='unknown backend never promotes to exclusion or recovery',passed=True))
        boundary=list(x)
        boundary[0]=-F(7,2)
        result=relax.exclude_relaxed_exterior(y,eta=eta,candidate=boundary,tolerance=tau,
            exterior_sample_indices=[0,1],side=(0,'lower'))
        assert result['status']=='excluded' and not result['query']['prior_containment_only']
        assert result['backend']['method']=='selected_native_side_outside_prior'
        assert not result['global_recovery_proved'] and not result['candidate_compatibility_checked']
        checks.append(dict(test='empty selected side distinguished from full prior containment',passed=True))
    finally:
        relax.backend.solve_smt2=old_backend
    for invalid in (dict(grid='binary64'),dict(side=(18,'lower')),dict(eta=1e-8),dict(tolerance=0)):
        args=dict(eta=eta,candidate=x,tolerance=tau,exterior_sample_indices=[0,1])
        args.update(invalid)
        try:
            relax.build_relaxed_exterior_query(y,**args)
        except (TypeError,ValueError):
            checks.append(dict(test='invalid input rejected',input=str(invalid),passed=True))
        else:
            raise AssertionError(invalid)
    write('controls.json',dict(record_sha256=h,truth_file_read=False,checks=checks,
        graph_audit=q['graph_audit'],sources=q['source_hashes']))
    print(json.dumps(dict(controls_passed=len(checks),declarations=len(declarations),smt_bytes=len(q['smt2'].encode()))))


def run_case(j,direction,indices,lift,shared,cuts,timeout):
    y,x,h,eta,tau = read_inputs()
    started=time.perf_counter()
    query=relax.build_relaxed_exterior_query(y,eta=eta,candidate=x,
        tolerance=tau,exterior_sample_indices=indices,side=(j,direction),lift_definitions=lift,shared_rotors=shared)
    if cuts:
        source=HERE.parent/'discovery/record_cuts.py'
        spec=importlib.util.spec_from_file_location('frozen_record_cuts',source)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        certificate_path=HERE.parent/'discovery/record_cuts.json'
        certificate=json.loads(certificate_path.read_text())
        graph=optical.export_graph(indices,prefix='relaxed_',observations={k:y[k] for k in indices},eta=eta)
        supplement=module.assertions(certificate,graph['metadata'],eta,source_observations=y)
        query['smt2']+='\n'.join(supplement['assertions'])+'\n'
        query['query_sha256']=hashlib.sha256(query['smt2'].encode()).hexdigest()
        query['observation_derived_cuts']={k:v for k,v in supplement.items() if k != 'assertions'}
        query['source_hashes']['experiments/global_recovery_2026_11_01/discovery/record_cuts.py']=hashlib.sha256(source.read_bytes()).hexdigest()
        query['source_hashes']['experiments/global_recovery_2026_11_01/discovery/record_cuts.json']=hashlib.sha256(certificate_path.read_bytes()).hexdigest()
        query['source_hashes'].update(certificate['source_hashes'])
    compile_seconds=time.perf_counter()-started
    key=f'side_{j}_{direction}_samples_'+ '-'.join(map(str,indices))+('_lifted' if lift else '')+('_shared' if shared else '')+('_cuts' if cuts else '')
    (HERE/f'{key}.smt2').write_bytes(query['smt2'].encode('utf-8'))
    result=backend.solve_smt2(query['smt2'],logic='QF_NRA',model_names=query['model_names'],
        timeout_ms=timeout,memory_mb=512,hard_wall_seconds=min(60,(timeout+999)//1000+3))
    metadata={k:v for k,v in query.items() if k != 'smt2'}
    write(f'{key}.json',dict(record_sha256=h,truth_file_read=False,candidate_used_only_to_define_accuracy_exterior=True,
        compile_seconds=compile_seconds,total_seconds=time.perf_counter()-started,
        status='excluded' if result['status']=='unsat' else 'unresolved',
        original_native_side_excluded=result['status']=='unsat',
        global_recovery_proved=False,query=metadata,backend=result))
    print(json.dumps(dict(query=key,status=result['status'],seconds=time.perf_counter()-started,reason=result.get('reason'))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--coordinate',type=int)
    parser.add_argument('--direction',choices=['lower','upper'],default='lower')
    parser.add_argument('--indices',default='0,1,2')
    parser.add_argument('--lift',action='store_true')
    parser.add_argument('--shared',action='store_true')
    parser.add_argument('--cuts',action='store_true')
    parser.add_argument('--timeout',type=int,default=3000)
    args=parser.parse_args()
    if args.coordinate is None:
        controls()
    else:
        run_case(args.coordinate,args.direction,[int(v) for v in args.indices.split(',')],args.lift,args.shared,args.cuts,args.timeout)
