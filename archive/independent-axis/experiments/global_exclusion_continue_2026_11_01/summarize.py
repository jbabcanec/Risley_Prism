"""Bind this continuation's saved evidence without rerunning searches."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads((HERE/p).read_text())
record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
assert digest(record)=='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
frozen={
 'solve.py':'40136ea33bf4b6c205b1dec3d694f38ac3795b410ea7e32bd55a591460fb2557',
 'recover.py':'e9669b085072599e0dfcbfd0152493f83a557e166439cb5de57682667843e46f',
 'certify_det2.py':'9386d7a5ba0309ec286ea3b5f485cdd67fa95821a998942e1b8d2eda0022d094',
 'spectral.py':'2dd26815eda35a6dcb4d0c2b2f8ef5622c7d45ca679162d7a2b75eb4f58aa42a'}
for name, expected in frozen.items():
    assert digest(ROOT/'risley_lattice'/name)==expected, name
backend=[]
for path in sorted((HERE/'dreal').glob('*result.json')):
    r=json.loads(path.read_text())
    if 'query_sha256' not in r:continue
    query=HERE/'dreal'/Path(r['query']).name
    assert digest(query)==r['query_sha256'], path.name
    backend.append(dict(artifact=str(path.relative_to(HERE)),
        query=query.name,status=r['status'],seconds=r['elapsed_seconds'],
        wall_limit_seconds=r['wall_limit_seconds']))
global_runs=[r for r in backend if 'native_union_' in r['query']]
assert len(global_runs)==2
assert all(r['status']=='TIMEOUT_UNRESOLVED' for r in global_runs)
anchored=read('anchored/SUMMARY.json')
assert all(r['status']=='unknown' for r in anchored['actual_bounded_queries'])
adversarial=read('adversarial/summary.json')
assert not adversarial['actual_accuracy_impossible']
rotor=read('rotor/record_replay.json')
assert rotor['status']=='record_bound_exact_replay_passed'
local=read('local_feasibility.json')
assert local['local_exact_target_met'] and not local['global_recovery_proved']
summary=dict(status='UNRESOLVED',requested_global_recovery_achieved=False,
    model='independent_axis',clock='ideal_k_over_20',native_tolerance=[1,1000],
    all18_physical_parameters_unknown=True,original_broad_priors=True,
    observation_record_sha256=digest(record),frozen_solver_hashes_verified=frozen,
    paper_edited_by_this_continuation=False,
    imported_coupled_model_results_used_as_independent_axis_proof=False,
    anchored_exclusion_runs=anchored['actual_bounded_queries'],
    backend_runs=backend,backend_global_exterior_runs=global_runs,
    adversarial_trials=len(adversarial['results']),
    adversarial_distant_actual_compatible_witness_found=False,
    speed_lag_cuts_replayed=rotor['all_lag_cuts_replayed'],
    speed_cut_tamper_controls=len(rotor['tamper_controls']),
    conditional_local_bound_maximum=local['maximum_native_bound'],
    local_scope='Only the explicit small membership box in local_feasibility.json; not the whole native .001 neighborhood or original prior',
    remaining_obligation='Exclude every original-prior physical competitor outside the exact native accuracy window; partial region cuts and local compatibility do not discharge this obligation.')
(HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
files=[p for p in HERE.rglob('*') if
       'runtime' not in p.relative_to(HERE).parts and
       '__pycache__' not in p.relative_to(HERE).parts and
       p.name!='MANIFEST.json' and p.is_file()]
files.extend(HERE/'runtime'/name for name in ('package_manifest.json','dependency_manifest.json'))
files.append(ROOT/'risley_lattice/anchored_exterior.py')
manifest={str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(files)}
(HERE/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(status=summary['status'],evidence_files=len(manifest),
                     dreal_global_runs=global_runs,frozen_solver_hashes_verified=True),indent=2))
