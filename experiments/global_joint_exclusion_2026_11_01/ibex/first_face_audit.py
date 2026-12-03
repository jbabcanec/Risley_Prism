"""Complete structural cover audit and deterministic arithmetic replay controls."""
from amplitude_phase import *
from check_sampled_sign_cones import decode
import first_face_order_cover as cover
import first_face_air_chart_probe as rays
import math
OUT=HERE/'first_face';RUN=OUT/'weighted_60s.json';LOG=RUN.with_suffix('.jsonl')
ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('prepare','replay','exact'));a=ap.parse_args()
run=json.loads(RUN.read_text());result=run['result'];meta=decode(json.loads((OUT/'input.json').read_text()))
if a.mode=='prepare':
 record=json.loads(RECORD.read_text());assert sha(RECORD)==meta['original_record_sha256']
 assert sha(OUT/'input.tsv')==run['input_sha256']==meta['input_sha256']
 assert sha(OUT/'input.json')==run['input_metadata_sha256'] and sha(LOG)==run['log_sha256']
 assert cover.digest(cover.foundations(record,'rays'))==cover.digest(meta['foundations'])
 assert tuple(tuple(p) for p in meta['exact_auxiliary_domain'])==rays.domain(96)
 binary=HERE/'binaries'/run['binary_sha256'];assert sha(binary)==run['binary_sha256']
 assert sha(binary.with_suffix('.cpp'))==run['source_sha256']
 assert sha(binary.with_suffix('.cpp'))==sha(HERE/'first_face_ibex.cpp')
 parts=(OUT/'input.tsv').read_text().split();assert parts[0]=='FIRST_FACE_RAYS_V1'
 root=tuple((float.fromhex(parts[1+2*j]),float.fromhex(parts[2+2*j])) for j in range(7))
 assert [list(p) for p in root]==result['root'] and root==meta['outward_binary_root']
 for (lo,hi),(a0,b0) in zip(root,rays.domain(96)):assert F(lo)<=a0<=b0<=F(hi)
 S,C=rays.face_bounds(96);assert F(float.fromhex(parts[15]))>=S and F(float.fromhex(parts[16]))<=C
 pending={'':root};counts=dict(positive_derivative=0,nonphysical=0,split=0);selected=[];leaves=[]
 strides={'positive_derivative':max(1,result['positive']//256),'nonphysical':max(1,result['nonphysical']//256)}
 with (OUT/'replay.tsv').open('w',newline='\n') as requests:
  requests.write(str(result['positive']+result['nonphysical'])+'\n')
  for line in LOG.open():
   row=json.loads(line);path=row['path'];assert path in pending;cell=pending.pop(path);kind=row['kind'];assert kind in counts
   counts[kind]+=1
   if kind=='split':
    j=row['dimension'];mid=float(row['midpoint']);assert type(j) is int and 0<=j<7 and math.isfinite(mid)
    assert cell[j][0]<mid<cell[j][1];left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
    pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
   else:
    if kind=='positive_derivative':assert math.isfinite(row['scaled_derivative_lower']) and row['scaled_derivative_lower']>0
    leaves.append(dict(path=path,kind=kind,lower=row.get('scaled_derivative_lower',0)))
    requests.write(' '.join(v.hex() for p in cell for v in p)+'\n')
    if (counts[kind]-1)%strides[kind]==0 and sum(r['kind']==kind for r in selected)<256:
     selected.append(dict(path=path,kind=kind,box=cell,ibex_lower=row.get('scaled_derivative_lower')))
 assert counts==dict(positive_derivative=result['positive'],nonphysical=result['nonphysical'],split=result['split'])
 assert sum(counts.values())==result['visited']
 reported={r['path']:tuple(tuple(p) for p in r['box']) for r in result['frontier']};assert pending==reported
 assert not pending and result['status']=='COMPLETE_FIRST_FACE_IBEX_COVER' and result['only_first_partial_proved'] is True
 save(OUT/'replay_expected.json',leaves);save(OUT/'exact_selected.json',selected)
 report=dict(status='COMPLETE_STRUCTURAL_FIRST_FACE_COVER',counts=counts,pending_cells=0,
  exact_original_domain_contained=True,record_foundations_replayed=True,all_input_source_binary_hashes_match=True,
  input_sha256=sha(OUT/'input.tsv'),run_sha256=sha(RUN),log_sha256=sha(LOG),replay_request_sha256=sha(OUT/'replay.tsv'),
  arithmetic_replayed=False,only_first_partial=True,global_recovery_proved=False)
 save(OUT/'structural_audit.json',report);print(json.dumps(report),flush=True)
elif a.mode=='replay':
 replay=json.loads((OUT/'all_leaf_replay.json').read_text());expected=json.loads((OUT/'replay_expected.json').read_text())
 assert replay['binary_sha256']==run['binary_sha256'] and replay['source_sha256']==run['source_sha256']
 assert replay['input_sha256']==run['input_sha256'];actual=replay['result'];assert len(actual)==len(expected)
 for before,after in zip(expected,actual):assert before['kind']==after['kind'] and before['lower']==after['lower']
 report=dict(status='TRUSTED_COMPLETE_FIRST_FACE_REPLAY',leaf_count=len(expected),every_kind_and_lower_bit_identical=True,
  structural_audit_sha256=sha(OUT/'structural_audit.json'),arithmetic_replay_sha256=sha(OUT/'all_leaf_replay.json'),
  binary_sha256=run['binary_sha256'],first_face_complete=True,pending_cells=0,
  trust_scope='Trusted IBEX interval arithmetic/compiler; complete closed auxiliary partition replayed',global_recovery_proved=False)
 save(OUT/'trusted_replay.json',report);print(json.dumps(report),flush=True)
else:
 selected=json.loads((OUT/'exact_selected.json').read_text());counts={};start=time.perf_counter();rows=[]
 for row in selected:
  exact=rays.enclosure(tuple(tuple(map(F,p)) for p in row['box']),96)
  assert exact['kind']==row['kind'],(row['path'],row['kind'],exact)
  counts[exact['kind']]=counts.get(exact['kind'],0)+1
  rows.append(dict(path=row['path'],**exact))
 report=dict(status='EXACT_DYADIC_CONTROL_PASS',selected_count=len(selected),counts=counts,seconds=time.perf_counter()-start,
  all_selected_classifications_match=True,scope='256 uniformly indexed positive and256 nonphysical leaves; not all-leaf exact replay',
  selected_inputs_sha256=sha(OUT/'exact_selected.json'),source_hashes=meta['foundations']['source_hashes'],rows=rows,global_recovery_proved=False)
 save(OUT/'exact_controls.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('rows','source_hashes')}),flush=True)
