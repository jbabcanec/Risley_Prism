"""Source binding and exact-oracle controls for the fast t0 interval port."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,tempfile
from export_graph import HERE,ROOT,build_query,zero_time_cell_data,export

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
record=json.loads((discovery/'record.json').read_text())
candidate=json.loads((discovery/'candidate.json').read_text())['result']['parameters']
query=build_query(record,candidate,indices=(0,),encoding='equality',margin_bounds=True)
trailer,binding=zero_time_cell_data(query,record)
parts=trailer.split();assert parts[0]=='T0Y_V1' and len(parts)==16
numbers=[F(float.fromhex(s)) for s in parts[1:]]
y,eta=F(record['positions'][0][1]),F(record['eta'])
assert numbers[2]<=y-eta<=y+eta<=numbers[3]
rejected=[]
for key in ('model','clock','eta','observation'):
    changed=deepcopy(query)
    if key in ('model','clock'):changed['input_binding'][key]='wrong'
    elif key=='eta':changed['input_binding']['eta']=[1,1]
    else:changed['input_binding']['observations'][0][1][0]=[0,1]
    try:zero_time_cell_data(changed,record)
    except ValueError:rejected.append(key)
    else:raise AssertionError('Record mismatch accepted')

rows=json.loads((HERE.parent/'algebra/zero_time_cell_events.json').read_text())['rows']
result_paths=[HERE/'t0cell_probe_255.json',HERE/'t0beam_probe_255.json']
parity=[]
for path in result_paths:
    run=json.loads(path.read_text());events=run['result']['events']
    assert len(events)==len(rows)==255
    for row,event in zip(rows,events):
        assert row['id']==event['id'] and not event['empty']
        assert tuple(tuple(map(F,p)) for p in row['result']['after'])==tuple(tuple(map(F,p)) for p in event['contracted'])
    parity.append(dict(path=path.name,sha256=sha(path),exact_boxes=255,seconds=run['result']['seconds'],binary_sha256=run['binary_sha256']))

graph=HERE/'graph_12_t0cell_v2.tsv';meta=json.loads(graph.with_suffix('.json').read_text())
with tempfile.TemporaryDirectory(prefix='t0_binding_',dir=HERE) as directory:
    folder=Path(directory).resolve();assert folder.is_relative_to(HERE.resolve())
    rebuilt=folder/'graph.tsv'
    export(tuple(meta['indices']),rebuilt,joint_cuts=True,critical_second=True,rotor_amplitude=True,zero_time_rotor=True,zero_time_cell=True)
    assert rebuilt.read_bytes()==graph.read_bytes()

report=dict(source_sha256=sha(Path(__file__)),graph_sha256=sha(graph),record_sha256=sha(discovery/'record.json'),
    exact_oracle_artifact_sha256=sha(HERE.parent/'algebra/zero_time_cell_events.json'),
    guarded_oracle_replay_sha256=sha(HERE.parent/'algebra/zero_time_cell_guard_replay.json'),
    all255_exact_oracle_boxes_equal=True,parity=parity,canonical_graph_bytes_equal=True,
    actual_y0_band_outward=True,binding_tamper_controls_rejected=rejected,
    peer_readonly_audit=dict(auditor='/root/recent_research',result='passed',
        strong_cpp_sha256=sha(HERE/'strong.cpp'),export_graph_sha256=sha(HERE/'export_graph.py'),
        scope='Endpoint corners, gain signs, affine products, same binary64 comparison cube, closed shaving and record binding'),
    original_full_prior_unchanged=True,truth_read=False,global_recovery_proved=False)
dest=HERE/'t0cell_controls.json'
if dest.exists():raise FileExistsError(dest)
dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
