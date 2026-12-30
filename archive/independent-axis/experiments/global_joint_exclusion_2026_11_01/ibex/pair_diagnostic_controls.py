"""Source-bound controls for the conditional pair-grid implementations."""
from pair_order_grid import *
from check_sampled_sign_cones import decode
paths=[HERE/'pair_order'/f'cube_1_20_{a}' for a in ('x','both','qualified')]
checks=[]
for path in paths:
 meta=json.loads((path/'input.json').read_text());run=json.loads((path/'run.json').read_text());summary=json.loads((path/'summary.json').read_text())
 assert hashlib.sha256((path/'masks.bin').read_bytes()).hexdigest()==meta['input_sha256']==run['input_sha256']
 assert hashlib.sha256((path/'cube.bin').read_bytes()).hexdigest()==summary['output_sha256']==run['output_sha256']
 assert summary['assumption']=='UNPROVED_FACE_MONOTONICITY' and not summary['exclusion_certificate_allowed']
 assert summary['complete_grid'] and not summary['global_recovery_proved']
 checks.append(dict(folder=path.name,status='pass',all_rows_processed=True,input_output_hashes_match=True))
overlap=decode(json.loads((paths[0]/'sign_overlap.json').read_text()))
reference=decode(json.loads((HERE.parent/'spectral/speed_sign_grid_0p05.json').read_text()))['proof']
assert overlap['sign_only_excluded_triples']==reference['excluded_grid_sign_cells']==64632321
report=dict(status='pass',grids=checks,sign_only_matches_independent_proved_grid=True,
 prior_sign_grid_excluded=64632321,no_conditional_result_promoted=True,
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
save(HERE/'pair_order/diagnostic_controls.json',report)
save(HERE/'pair_order/cube_1_100_x/sign_overlap_interrupted.json',dict(status='timeout',hard_wall_limit_seconds=45,
 command=['pair_cone_overlap.py','--folder','cube_1_100_x'],source_sha256=hashlib.sha256((HERE/'pair_cone_overlap.py').read_bytes()).hexdigest(),
 overlap_result=None,no_partial_count_claimed=True,global_recovery_proved=False))
print(json.dumps(report),flush=True)
