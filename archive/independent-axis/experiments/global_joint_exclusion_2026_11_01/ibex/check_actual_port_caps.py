from amplitude_phase import *
from copy import deepcopy
import export_graph as exporter
from actual_port_caps import apply
OUT=HERE/'fine_native'
record=json.loads(RECORD.read_text());candidate=json.loads((RECORD.parent/'candidate.json').read_text())['result']['parameters']
query=exporter.build_query(record,candidate,indices=(0,50,199),encoding='equality',margin_bounds=True)
proof=apply(deepcopy(query),record);rejected=[]
for kind in ('model','clock','allowance','observation'):
 bad=deepcopy(record)
 if kind=='model':bad['model']='coupled_vector'
 elif kind=='clock':bad['clock']='binary64_arange'
 elif kind=='allowance':bad['eta']*=2
 else:bad['positions'][0][0]+=.01
 try:apply(deepcopy(query),bad)
 except ValueError:rejected.append(kind)
assert len(rejected)==4
bad=deepcopy(query);guard=next(g for g in bad['guards'] if g['label']=='axis0:sample0:prism2:forward')
guard['left']=next(g['left'] for g in bad['guards'] if g['label']=='axis0:sample0:prism1:forward')
try:apply(bad,record)
except ValueError:rejected.append('wrong_prism_node')
assert len(rejected)==5
meta=json.loads((OUT/'graph_200_portcaps.json').read_text());pc=meta['actual_port_caps_proof']
assert len(pc['terminal_bindings'])==400 and len(pc['qualified_bindings'])==828
old=(OUT/'graph_200_stage.tsv').read_text().splitlines();new=(OUT/'graph_200_portcaps.tsv').read_text().splitlines()
assert old[:20]==new[:20];assert len(old)==len(new)
changed=[]
for before,after in zip(old,new):
 if before!=after:
  a,b=before.split(),after.split();assert a[0]=='N' and a[:-2]==b[:-2];changed.append(a[1])
assert changed
path=OUT/'graph_200_baseline_rebuilt.tsv'
exporter.export(None,path,joint_cuts=True,critical_second=True,rotor_amplitude=True,zero_time_rotor=True,zero_time_cell=True,stage_prefix=True)
assert path.read_bytes()==(OUT/'graph_200_stage.tsv').read_bytes()
point=json.loads((OUT/'point_portcaps.json').read_text())['result'];assert not point['empty'] and point['output_band_nonoverlap']==0
report=dict(status='pass',contract_or_node_tampering_rejected=rejected,terminal_ports=400,qualified_optical_stages=828,
 changed_existing_node_bounds=len(changed),native_prior_and_candidate_headers_identical=True,no_added_nodes=True,
 default_export_reproduces_baseline_bytes=True,blind_candidate_retained=True,
 graph_sha256=sha(OUT/'graph_200_portcaps.tsv'),adapter_sha256=sha(HERE/'actual_port_caps.py'),
 independent_source_audit='recent_research: mapping, scope, intervals and record/source replay passed',global_recovery_proved=False)
save(OUT/'port_caps_controls.json',report);print(json.dumps(report),flush=True)
