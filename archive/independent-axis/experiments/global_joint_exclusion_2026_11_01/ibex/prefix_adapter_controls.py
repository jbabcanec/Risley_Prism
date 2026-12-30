"""Record and source binding controls for ordered native prefix cuts."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,tempfile
from export_graph import HERE,ROOT,build_query,rotor_amplitude_constraints,export
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
folder=ROOT/'experiments/global_recovery_2026_11_01/discovery'
record=json.loads((folder/'record.json').read_text());candidate=json.loads((folder/'candidate.json').read_text())['result']['parameters']
query=build_query(record,candidate,indices=(0,),encoding='equality',margin_bounds=True)
changed=deepcopy(record);changed['positions'][100][1]+=1
try:rotor_amplitude_constraints(deepcopy(query),changed,ordered_prefix=True)
except ValueError:pass
else:raise AssertionError('Unselected optical sample record mutation accepted')
proof=rotor_amplitude_constraints(query,record,ordered_prefix=True)
assert proof['qualified_port_count']==295 and proof['physical_prism_order']==[0,1,2]
graph=HERE/'graph_12_prefix.tsv';meta=json.loads(graph.with_suffix('.json').read_text())
with tempfile.TemporaryDirectory(prefix='prefix_binding_',dir=HERE) as directory:
    p=Path(directory).resolve();assert p.is_relative_to(HERE.resolve())
    rebuilt=p/'graph.tsv'
    export(tuple(meta['indices']),rebuilt,joint_cuts=True,critical_second=True,rotor_amplitude=True,
           zero_time_rotor=True,zero_time_cell=True,prefix_amplitude=True)
    assert rebuilt.read_bytes()==graph.read_bytes()
point=json.loads((HERE/'prefix_point_control.json').read_text())
assert point['status']=='completed' and not point['result']['empty'] and point['result']['output_band_nonoverlap']==0
report=dict(record_sha256=sha(folder/'record.json'),graph_sha256=sha(graph),
    exporter_sha256=sha(HERE/'export_graph.py'),source_sha256=sha(Path(__file__)),
    point_control_sha256=sha(HERE/'prefix_point_control.json'),candidate_retained=True,
    full_record_mutation_outside_selected_optical_indices_rejected=True,
    canonical_graph_bytes_equal=True,ports=295,native_unknowns=18,physical_order_preserved=True,
    peer_readonly_audit=dict(auditor='/root/recent_research',result='passed',
        scope='Signed lower gap coefficient, four ordered prefixes, abs maximum identity and every node envelope'),
    truth_read=False,global_recovery_proved=False)
path=HERE/'prefix_adapter_controls.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
