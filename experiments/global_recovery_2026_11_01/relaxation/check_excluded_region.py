"""Replay the independently derived small-wedge exclusion through exact SMT.

This is a positive plumbing control, not a new exclusion theorem or global
recovery. All other fifteen physical coordinates range over their full prior.
"""
from check_relaxation import HERE, read_inputs, write
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from risley_lattice import exterior_relaxation as relax
from risley_lattice import exact_smt_graph as optical
from risley_lattice import exact_real_backend as backend

y,x,record_hash,eta,tau=read_inputs()
indices=[0,1,2,50,100,199]
query=relax.build_relaxed_exterior_query(y,eta=eta,candidate=x,tolerance=tau,
    exterior_sample_indices=indices,side=(3,'upper'),shared_rotors=True,lift_definitions=True)
source=HERE.parent/'discovery/record_cuts.py'
spec=importlib.util.spec_from_file_location('record_cuts_region_control',source)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
certificate_path=HERE.parent/'discovery/record_cuts.json'
certificate=json.loads(certificate_path.read_text())
graph=optical.export_graph(indices,prefix='relaxed_',observations={k:y[k] for k in indices},eta=eta)
cuts=module.assertions(certificate,graph['metadata'],eta,source_observations=y)
assert cuts['collective_cut_added'] and cuts['certificate_recomputed']
radius=F(certificate['collective_wedge']['radius'])
# Every point in the tested cube is in the queried ax1 upper exterior. Hence
# UNSAT excludes the whole cube, rather than merely its intersection with a side.
assert relax.native_bounds(3,x[3]+tau)[1] < -radius
region=[f'(assert (<= (* relaxed_a{i} relaxed_a{i}) {module.rational(radius*radius)}))'
        for i in (1,2,3)]
text=query['smt2']+'\n'.join(cuts['assertions']+region)+'\n'
path=HERE/'excluded_small_wedge_region.smt2'
path.write_bytes(text.encode())
result=backend.solve_smt2(text,logic='QF_NRA',model_names=query['model_names'],
    timeout_ms=3000,memory_mb=512,hard_wall_seconds=6)
assert result['status']=='unsat',result
sources=dict(query['source_hashes'],**certificate['source_hashes'])
sources[str(source.relative_to(HERE.parents[2]))]=hashlib.sha256(source.read_bytes()).hexdigest()
sources[str(certificate_path.relative_to(HERE.parents[2]))]=hashlib.sha256(certificate_path.read_bytes()).hexdigest()
write('excluded_small_wedge_region.json',dict(record_sha256=record_hash,eta=str(eta),
    query_sha256=hashlib.sha256(text.encode()).hexdigest(),backend=result,
    excluded_region=dict(transformed_wedge_absolute_upper=str(radius),coordinates=[3,4,5],
        remaining_fifteen_coordinates='entire original broad prior'),
    all_region_points_imply_selected_native_exterior=True,
    proof_source='Existing scan-excursion theorem, exactly replayed by record_cuts.py',
    new_optical_exclusion_theorem=False,positive_control=True,
    complete_native_coordinate_side_excluded=False,global_recovery_proved=False,
    cuts={k:v for k,v in cuts.items() if k!='assertions'},source_hashes=sources,
    truth_file_read=False))
print(json.dumps(dict(status=result['status'],region_radius=str(radius),
    global_recovery_proved=False,backend_seconds=result.get('elapsed_seconds'))))
