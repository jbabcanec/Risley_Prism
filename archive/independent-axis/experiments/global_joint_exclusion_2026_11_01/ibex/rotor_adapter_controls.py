"""Source/record binding and canonical graph checks for rotor amplitude cuts."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,tempfile
from export_graph import HERE,ROOT,build_query,check_record_binding,export

discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
record=json.loads((discovery/'record.json').read_text())
candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
query=build_query(record,candidate,indices=(0,),encoding='equality',margin_bounds=True)
check_record_binding(query,record)
rejected=[]
for name in ('model','clock','eta','observation'):
    changed=deepcopy(query)
    if name in ('model','clock'):changed['input_binding'][name]='wrong'
    elif name=='eta':changed['input_binding']['eta']=[1,1]
    else:changed['input_binding']['observations'][0][1][0]=[0,1]
    try:check_record_binding(changed,record)
    except ValueError:rejected.append(name)
    else:raise AssertionError('Binding mismatch accepted')

with tempfile.TemporaryDirectory(prefix='rotor_graph_control_',dir=HERE) as directory:
    folder=Path(directory).resolve()
    if not folder.is_relative_to(HERE.resolve()):raise ValueError('Temporary path outside workspace')
    dest=folder/'graph.tsv'
    meta=json.loads((HERE/'graph_12_rotor.json').read_text())
    export(tuple(meta['indices']),dest,joint_cuts=True,critical_second=True,rotor_amplitude=True)
    assert dest.read_bytes()==(HERE/'graph_12_rotor.tsv').read_bytes()

report=dict(binding_tamper_controls_rejected=rejected,canonical_graph_regeneration_exact=True,
    qualified_ports=meta['rotor_amplitude_proof']['qualified_port_count'],all_record_samples_considered=True,
    full_optical_traces=len(meta['indices']),additional_native_unknowns=0,truth_read=False,
    candidate_used_only_to_rebuild_existing_target_bookkeeping=True,
    graph_sha256=hashlib.sha256((HERE/'graph_12_rotor.tsv').read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
path=HERE/'rotor_adapter_controls.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
