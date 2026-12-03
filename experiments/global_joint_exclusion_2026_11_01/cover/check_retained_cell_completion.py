"""Independent cell-coverage controls; original proof artifacts are untouched."""
from pathlib import Path
import json,hashlib,copy,shutil,tempfile,sys,time
import verify_retained_cell as proof
from verify_cover import sha,graph_contract,audit_events,load_prefix,box

HERE=Path(__file__).resolve().parent;IBEX=HERE.parent/'ibex'
ORIGINAL=IBEX/'normalized/tree480'

def linux(path):
 s=Path(path).resolve().as_posix()
 return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s

def main():
 started=time.perf_counter();graph=IBEX/'normalized/graph_12_v3.tsv'
 prior,target,binding=graph_contract(graph,proof.DISCOVERY/'record.json',proof.DISCOVERY/'candidate.json')
 events,ignored=load_prefix(ORIGINAL/'cover45.cover.jsonl');run=json.loads((ORIGINAL/'cover45.json').read_text())
 root=box(events[0]['input'])
 state=audit_events(prior,target,events,run['result'],{1:root},2)
 assert not ignored and len(events)==8891 and len(state['excluded'])==4446 and state['splits']==4445
 assert not state['pending'] and not state['covered']
 # Independently reject missing leaves and a split that omits a closed side.
 structural={}
 for label,changed in [('missing_terminal_leaf',events[:-1]),('invalid_split_midpoint',copy.deepcopy(events))]:
  if label=='invalid_split_midpoint':
   first=next(e for e in changed if e['action']=='split');first['midpoint']=first['contracted'][first['dimension']][0]
  try:audit_events(prior,target,changed,run['result'],{1:root},2)
  except ValueError:structural[label]=True
  else:raise AssertionError('Structural tamper accepted: '+label)
 # A coherent forged execution: all saved reports claim the broad root empty.
 # Old saved-output-only validators accepted this. Fresh execution must reject.
 with tempfile.TemporaryDirectory(prefix='retained_forgery_',dir=HERE) as temporary:
  directory=Path(temporary)
  for name in ('scope.json','seed.tsv','cover45.json','replay.json'):
   shutil.copy2(ORIGINAL/name,directory/name)
  event=dict(id=1,input=events[0]['input'],rounds=1,empty=True,action='excluded')
  (directory/'cover45.cover.jsonl').write_text(json.dumps(event)+'\n')
  forged=copy.deepcopy(run);result=forged['result']
  result.update(visited=1,excluded=1,accuracy_covered=0,splits=0,frontier_count=0,complete_cover=True,frontier=[],next_id=2)
  forged['stdout']=json.dumps(result)
  (directory/'cover45.json').write_text(json.dumps(forged))
  text='RISLEY_IBEX_REPLAY_V1 1\n1 1 '+' '.join(float(v).hex() for p in event['input'] for v in p)+'\n'
  requests=directory/'replay_inputs.tsv';requests.write_text(text,encoding='utf8',newline='\n')
  replay=json.loads((directory/'replay.json').read_text());replay['result']['events']=[dict(id=1,empty=True)]
  replay['stdout']=json.dumps(replay['result']);replay['command'][7]=linux(requests);replay['resume_sha256']=sha(requests)
  (directory/'replay.json').write_text(json.dumps(replay))
  try:proof.derive(directory)
  except ValueError as error:
   if 'Fresh interval execution contradicts' not in str(error):raise
   forged_rejection=str(error)
  else:raise AssertionError('Coherently forged full-cell exclusion accepted')
 # The completed certificate has no authority over the complement or full prior.
 certificate_path=ORIGINAL/'certificate_v3.json';certificate=json.loads(certificate_path.read_text())
 for name,expected in certificate['source_hashes'].items():
  assert sha(proof.ROOT/name)==expected,'Changed positive certificate source: '+name
 assert certificate['global_recovery_proved'] is False and certificate['all_unselected_regions_retained'] is True
 assert certificate['exact_native_full_cell'][:3]!=[[str(a),str(b)] for a,b in prior[:3]]
 assert certificate['frontier_count']==0 and certificate['unknown_native_parameters']==18
 for j in range(6,18):assert certificate['exact_native_full_cell'][j]==[str(v) for v in prior[j]]
 report=dict(schema='independent_retained_cell_completion_controls.v1',source_sha256=sha(Path(__file__)),
  verifier_sha256=sha(Path(proof.__file__)),certificate_sha256=sha(certificate_path),
  graph_sha256=sha(graph),tree_sha256=sha(ORIGINAL/'cover45.cover.jsonl'),
  exact_closed_tree_checked=True,nodes=8891,excluded_leaves=4446,splits=4445,frontier_count=0,
  structural_tampers=structural,coherently_forged_execution_rejected=True,forged_rejection=forged_rejection,
  exact_category_and_full_hardware_scope_checked=True,beam_y_complement_restored=True,
  all_complementary_frequency_wedge_cells_retained=True,scope_is_one_native_cell_only=True,
  saved_proof_artifacts_modified=False,seconds=time.perf_counter()-started,global_recovery_proved=False)
 output=ORIGINAL/'independent_completion_controls.json'
 if output.exists():raise FileExistsError(output)
 output.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
