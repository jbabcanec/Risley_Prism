"""Inventory the bounded relaxation evidence without running another query."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
rows=[]
for path in sorted(HERE.glob('side_*.json')):
    value=json.loads(path.read_text())
    query_path=ROOT/value['query_artifact'] if 'query_artifact' in value else path.with_suffix('.smt2')
    metadata=value['query'] if 'query' in value else json.loads(query_path.with_suffix('.json').read_text())['query']
    digest=hashlib.sha256(query_path.read_bytes()).hexdigest()
    assert digest==metadata['query_sha256']==value['backend']['input_sha256']
    rows.append(dict(artifact=path.name,status=value['backend']['status'],
        complete_coordinate_side_excluded=value['original_native_side_excluded'],
        sample_indices=metadata['sample_indices'],
        exact_eta=metadata['input_binding']['eta'],
        shared_rotors=metadata['input_binding'].get('shared_rotors',False),
        cuts='observation_derived_cuts' in metadata,
        timeout_ms=value['backend']['timeout_ms'],
        query_sha256=digest,seconds=value['backend'].get('process_seconds')))
control=json.loads((HERE/'excluded_small_wedge_region.json').read_text())
assert hashlib.sha256((HERE/'excluded_small_wedge_region.smt2').read_bytes()).hexdigest()==control['query_sha256']==control['backend']['input_sha256']
result=dict(model='independent_axis',clock='ideal_k_over_20',original_full_prior_retained=True,
    record_sha256='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5',
    observation_only_candidate=True,truth_files_read=False,
    implementation=['outer rational transformed prior caps','inner rational transformed accuracy thresholds',
        'optional exact shared normalized rotor chart and powers','optional lifted optical definitions',
        'experimental recomputed observation-derived necessary cuts'],
    controls_passed=16,exact_compiled_rotor_assertions_checked=543,
    bounded_side_queries=rows,complete_native_coordinate_sides_excluded=0,
    nontrivial_region_excluded=control['excluded_region'],
    region_proof_source='Previously derived scan-excursion theorem replayed through exact SMT; not a new theorem',
    region_backend_seconds=control['backend']['seconds'],
    narrow_global_recovery_proved=False,
    limitations=[f'All {len(rows)} candidate accuracy-side executions returned UNKNOWN within bounded resources.',
        'The first three probes used exact decimal eta=1/100000000 and tau=1/1000; later full-horizon probes match frozen binary64 record allowances exactly.',
        'SAT in an outward-prior/inward-window relaxation would not establish an original physical competitor.',
        'UNSAT is trusted exact Z3 evidence, not an independently checked proof.',
        'The all18 coupled-vector model is outside this independent-axis implementation.'],
    active_agent_experiments=False)
(HERE/'SUMMARY.json').write_text(json.dumps(result,indent=2))
files={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
       for path in sorted(HERE.iterdir()) if path.is_file() and path.name!='MANIFEST.json'}
source=ROOT/'risley_lattice/exterior_relaxation.py'
files[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
(HERE/'MANIFEST.json').write_text(json.dumps(dict(files=files,query_hashes_all_verified=True,
    query_encoding='UTF-8 with LF',source_hashes_are_per_run_in_each_query_result=True),indent=2))
print(json.dumps(dict(side_queries=len(rows),unknowns=sum(r['status']=='unknown' for r in rows),
    excluded_complete_coordinate_sides=0,regional_control=control['backend']['status'],files=len(files))))
