"""Read-only contractor controls and canonical optional-cut regeneration."""
from pathlib import Path
import hashlib,json,tempfile
HERE=Path(__file__).resolve().parent
from export_graph import export,ROOT
def read(name):return json.loads((HERE/name).read_text())

a=read('strong_frontier_stateless.json')['result']['events']
b=read('strong_frontier_stateless_reverse.json')['result']['events']
assert {e['id']:e for e in a}=={e['id']:e for e in b}
x=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json').read_text())['result']['parameters']
narrow={}
for strategy in ('hc4','polytope'):
    r=read('strong_neighborhood_'+strategy+'.json')['result'];cell=r['events'][0]
    assert not cell['empty']
    assert all(lo<=value<=hi for value,(lo,hi) in zip(x,cell['contracted']))
    narrow[strategy]=dict(seconds=r['seconds'],candidate_retained=True,
        max_native_radius=max((hi-lo)/2 for lo,hi in cell['contracted']))

with tempfile.TemporaryDirectory(prefix='graph_control_',dir=HERE) as directory:
    dest=Path(directory).resolve()
    if not dest.is_relative_to(HERE.resolve()):raise ValueError('Temporary path outside controlled workspace')
    copy=dest/'copy.tsv'
    indices=tuple(read('graph_12_gap.json')['indices'])
    export(indices,copy,joint_cuts=True,normal_gap=True)
    assert copy.read_bytes()==(HERE/'graph_12_gap.tsv').read_bytes()

report=dict(stateless_reverse_order_replay_exact=True,events=len(a),
    candidate_neighborhood_diagnostic_only=narrow,candidate_box_used_for_global_exclusion=False,
    optional_gap_graph_canonical_regeneration_exact=True,
    lp_status_audit='Pinned source calls interval-validated solve_var; parent audited upstream_audit manifest',
    lp_source_manifest_sha256=hashlib.sha256((HERE/'upstream_audit/manifest.json').read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
path=HERE/'strong_controls.json'
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
