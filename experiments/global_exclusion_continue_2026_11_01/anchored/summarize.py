"""Hash and summarize anchored evidence without launching further queries."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
rows=[]
for path in sorted(HERE.glob('side_*.json')):
    result=json.loads(path.read_text())
    query_path=path.with_suffix('.smt2')
    digest=hashlib.sha256(query_path.read_bytes()).hexdigest()
    assert digest==result['query']['query_sha256']==result['backend']['input_sha256']
    rows.append(dict(artifact=path.name,query_sha256=digest,status=result['backend']['status'],
        geometry_mode=result['query']['input_binding'].get('geometry_mode','source_only'),
        sample_indices=result['query']['sample_indices'],timeout_ms=result['backend']['timeout_ms'],
        original_native_side_excluded=result['original_native_side_excluded']))
summary=dict(model='independent_axis',clock='ideal_k_over_20',all18_native_parameters_unknown=True,
    input_record_sha256='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5',
    actual_bounded_queries=rows,complete_native_coordinate_sides_excluded=0,
    all_query_bytes_match_backend_inputs=True,narrow_global_recovery_proved=False,
    source_only_elimination_has_no_rank_exception=True,
    geometry_elimination_preserves_separate_zero_determinant_branch=True,
    source_controls=json.loads((HERE/'controls.json').read_text()),
    geometry_controls=json.loads((HERE/'geometry_controls.json').read_text()),
    floating_parity=json.loads((HERE/'physical_parity.json').read_text()),
    active_agent_experiments=False)
(HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
files={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
       for path in sorted(HERE.iterdir()) if path.is_file() and path.name!='MANIFEST.json'}
source=ROOT/'risley_lattice/anchored_exterior.py'
files[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
(HERE/'MANIFEST.json').write_text(json.dumps(dict(files=files,all_query_hashes_verified=True),indent=2)+'\n')
print(json.dumps(dict(queries=len(rows),unknowns=sum(row['status']=='unknown' for row in rows),files=len(files))))
