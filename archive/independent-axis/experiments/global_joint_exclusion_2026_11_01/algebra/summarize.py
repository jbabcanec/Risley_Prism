"""Inventory joint algebra/contractor evidence without another experiment."""
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
proof=json.loads((HERE/'joint_bound_certificate.json').read_text())
rows=[]
for path in sorted(HERE.glob('joint_contract_*.json')):
    value=json.loads(path.read_text());result=value['result'];gap=value.get('normal_gap_transformation')
    rows.append(dict(artifact=path.name,seconds=value['seconds'],status=value['status'],
        termination=result['termination'],constraint_visits=result['constraint_visits'],
        auxiliary_and_other_bound_updates=result['bound_updates'],
        native_physical_interval_changes=len(value['physical_parameter_bound_updates']),
        normal_gap_substitution=gap is not None,
        exact_source_rows_inverse_replayed=None if gap is None else gap['source_rows_inverse_replayed'],
        record_sha256=value['record_sha256'],proof_sha256=value['proof_sha256']))
summary=dict(model='independent_axis',clock='ideal_k_over_20',all18_parameters_unknown=True,
    original_native_prior=True,coarse_angular_outer_box_not_claimed=True,
    first_outgoing_joint_squared_upper=proof['certificate']['first_outgoing_joint_squared_upper'],
    second_normalized_exit_root_squared_sum_lower=proof['certificate']['second_normalized_exit_root_squared_sum_lower'],
    orientation_cover_cells=proof['certificate']['orientation_cover_cells'],
    exact_certificate_replay=proof['exact_replay_passed'],
    full_record_contractor_results=rows,
    internal_simultaneous_near_critical_box_excluded=True,
    individual_exit_root_zero_not_removed=True,
    physical_parameter_envelope_contraction_demonstrated=False,
    narrow_global_recovery_proved=False,candidate_or_generating_parameters_read=False,
    active_agent_experiments=False)
(HERE/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
files={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
       for path in sorted(HERE.iterdir()) if path.is_file() and path.name!='MANIFEST.json'}
(HERE/'MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
print(json.dumps(dict(contractor_runs=len(rows),physical_interval_changes=0,files=len(files))))
