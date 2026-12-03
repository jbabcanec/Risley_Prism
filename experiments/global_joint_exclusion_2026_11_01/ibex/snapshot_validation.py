"""Replay and scope checks for lifted interval snapshots before LP use.

The arithmetic trust boundary is the archived directed-interval IBEX kernel.
This module verifies its complete helper replay, canonical graph bytes, and
the original requested native cells; it does not assert global recovery.
"""
from linear_probe import *
import tempfile,subprocess
from risley_lattice.exact_prior import export_prior

FLAGS=('joint_cuts','normal_gap','critical_second','rotor_amplitude','zero_time_rotor',
       'zero_time_cell','prefix_amplitude','separate_prefix_templates','clip_native_prefix',
       'stage_prefix','actual_port_caps','paired_rotors')
TRUSTED_BINARY='00fff12334c39cc61767f8e280534b39d348d9b74451eeb5f005230be36a6ba0'
TRUSTED_SOURCE='64b8343ed802171eba2d82a193cb3a62de789f0ee9cf9ca5e4cb033f276cd0f2'
TRUSTED_LIBRARY='fa8aa654be5a6caa9d30fcb29257b213b7e624af0be4e01aa08fe480f8a748d5'

def source_replay(value):
 if isinstance(value,dict):
  for key,item in value.items():
   if key=='source_hashes':
    for path,expected in item.items():
     if sha(ROOT/path)!=expected:raise ValueError('Changed proof source: '+path)
   else:source_replay(item)
 elif isinstance(value,list):
  for item in value:source_replay(item)

def canonical_graph(graph):
 metadata=json.loads(graph.with_suffix('.json').read_text());source_replay(metadata)
 if metadata.get('schema')=='risley.normalized_native_DAG.v1':
  import normalized_native_graph
  if not normalized_native_graph.verify(graph):raise ValueError('Normalized graph replay failed')
 else:
  import export_graph
  with tempfile.TemporaryDirectory(prefix='canonical_lp_',dir=graph.parent) as directory:
   path=Path(directory)/'graph.tsv'
   kwargs={key:metadata[key] for key in FLAGS if key in metadata}
   export_graph.export(tuple(metadata['indices']),path,**kwargs)
   if path.read_bytes()!=graph.read_bytes():raise ValueError('Canonical graph bytes changed')
 if sha(graph)!=metadata['graph_sha256']:raise ValueError('Graph metadata digest mismatch')
 return metadata

def live_replay(graph,requests):
 """Execute the pinned kernel; never treat two agreeing JSON files as proof."""
 runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
 if sha(runtime/'unpacked/opt/libibex/2.7.4/lib/libibex.so')!=TRUSTED_LIBRARY:raise ValueError('Trusted interval library changed')
 def linux(path):
  path=Path(path).resolve();s=path.as_posix()
  return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
 with tempfile.TemporaryDirectory(prefix='live_lp_',dir=graph.parent) as directory:
  output=Path(directory)/'snapshot.json'
  command=['wsl','--distribution','Ubuntu','--','python3',linux(HERE/'snapshot_run.py'),
   '--graph',linux(graph),'--requests',linux(requests),'--output',linux(output),
   '--binary',linux(HERE/'binaries'/TRUSTED_BINARY),'--seconds','20']
  result=subprocess.run(command,capture_output=True,text=True,timeout=40)
  if result.returncode:raise RuntimeError('Archived interval replay failed: '+result.stderr)
  return json.loads(output.read_text())

def validate(graph,snapshot_path,replayed_path,requests,selection):
 graph=Path(graph);snapshot_path=Path(snapshot_path);replayed_path=Path(replayed_path)
 requests=Path(requests);selection=Path(selection)
 snapshot=json.loads(snapshot_path.read_text());replayed=json.loads(replayed_path.read_text())
 metadata=canonical_graph(graph)
 operators,mapping,initial=expand_graph(graph)
 for report in (snapshot,replayed):
  for field,expected in (('graph_sha256',sha(graph)),('graph_metadata_sha256',sha(graph.with_suffix('.json'))),('requests_sha256',sha(requests))):
   if report[field]!=expected:raise ValueError('Snapshot binding changed: '+field)
  binary=HERE/'binaries'/report['binary_sha256'];build=json.loads(binary.with_suffix('.json').read_text())
  if report['binary_sha256']!=TRUSTED_BINARY or report['source_sha256']!=TRUSTED_SOURCE:raise ValueError('Unrecognized interval kernel')
  if sha(binary)!=report['binary_sha256'] or sha(binary.with_suffix('.cpp'))!=report['source_sha256'] or build!=report['build']:
   raise ValueError('Archived interval runtime changed')
  if operators!=report['result']['operators'] or mapping!=report['result']['original_mapping']:
   raise ValueError('Snapshot expanded graph differs')
 if snapshot['binary_sha256']!=replayed['binary_sha256'] or snapshot['source_sha256']!=replayed['source_sha256']:
  raise ValueError('Replay did not use the same executable/source')
 fresh=live_replay(graph,requests)
 for key in ('graph_sha256','graph_metadata_sha256','requests_sha256','binary_sha256','source_sha256'):
  if fresh[key]!=snapshot[key]:raise ValueError('Actual interval execution binding differs')
 for key in ('operators','original_mapping','events'):
  if fresh['result'][key]!=snapshot['result'][key]:raise ValueError('Actual full-helper execution differs: '+key)
 a=snapshot['result']['events'];b=replayed['result']['events']
 if len(a)!=len(b):raise ValueError('Incomplete helper replay')
 for left,right in zip(a,b):
  for field in ('id','empty','contracted','node_bounds_hex'):
   if left[field]!=right[field]:raise ValueError('Helper replay differs: '+field)
 selected=decode(json.loads(selection.read_text()));parent=HERE/'fine_native/selection.json'
 if selected['parent_selection_sha256']!=sha(parent):raise ValueError('Selection parent changed')
 original=decode(json.loads(parent.read_text()))['cells'];expected=[original[j] for j in selected['indices_in_uniform512']]
 if dual.digest(expected)!=dual.digest(selected['cells']):raise ValueError('Selected native cells changed')
 lines=requests.read_text().splitlines()
 if lines[0]!='RISLEY_IBEX_REPLAY_V1 '+str(len(a)):raise ValueError('Request count mismatch')
 if len(lines)!=len(a)+1 or len(selected['cells'])!=len(a):raise ValueError('Incomplete requests/selection')
 priors=[tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates']]
 scopes=[]
 for event,line,cell in zip(a,lines[1:],selected['cells']):
  row=line.split()
  if len(row)!=38 or int(row[0])!=cell['id'] or int(row[0])!=event['id'] or row[1]!='1':raise ValueError('Request order/call count changed')
  request=tuple(tuple(F(float.fromhex(x)) for x in row[2+2*j:4+2*j]) for j in range(18))
  exact=tuple(tuple(map(F,p)) for p in cell['exact_native_cell'])
  if len(exact)!=18 or len(cell['box'])!=18 or any(len(p)!=2 for p in exact+tuple(cell['box'])):raise ValueError('Incomplete native selected cell')
  if request!=tuple(tuple(map(F,p)) for p in cell['box']):raise ValueError('Request differs from selected outward cell')
  for native,outer,prior in zip(exact,request,priors):
   if not prior[0]<=native[0]<=native[1]<=prior[1]:raise ValueError('Exact selected cell outside original prior')
   if not outer[0]<=native[0]<=native[1]<=outer[1]:raise ValueError('Native exact cell not enclosed by request')
   # Extra outer binary slivers are permitted; the exact cell is authoritative.
  if event['empty']:raise ValueError('LP pilot requires a nonempty helper snapshot')
  bounds=tuple(tuple(F(float.fromhex(x)) for x in pair) for pair in event['node_bounds_hex'])
  if len(bounds)!=len(initial) or len(event['node_bounds'])!=len(initial):raise ValueError('Incomplete helper vector')
  if bounds[:18]!=tuple(tuple(map(F,p)) for p in event['contracted']):raise ValueError('Native/helper snapshot mismatch')
  for actual,declared,printed in zip(bounds,initial,event['node_bounds']):
   if tuple(map(F,printed))!=actual or actual[0]>actual[1]:raise ValueError('Invalid helper interval serialization')
   if declared and not declared[0]<=actual[0]<=actual[1]<=declared[1]:raise ValueError('Helper escaped declared outer graph bound')
  for result,asked in zip(bounds[:18],request):
   if not asked[0]<=result[0]<=result[1]<=asked[1]:raise ValueError('Native contractor enlarged request')
  scopes.append(dict(cell_id=cell['id'],original_exact_native_cell=exact,original_outward_request=request,
    contracted_native_box=bounds[:18],helper_bounds_binding=dual.digest(bounds)))
 return dict(schema='complete_lifted_snapshot_validation.v1',complete_helper_same_binary_replay=True,
  canonical_graph_byte_replay=True,selection_and_original_request_verified=True,
  freshly_executed_full_helper_replay=True,
  graph_sha256=sha(graph),graph_metadata_sha256=sha(graph.with_suffix('.json')),
  snapshot_sha256=sha(snapshot_path),replay_sha256=sha(replayed_path),requests_sha256=sha(requests),selection_sha256=sha(selection),
  runtime_binary_sha256=snapshot['binary_sha256'],runtime_source_sha256=snapshot['source_sha256'],
  runtime_build_sha256=sha((HERE/'binaries'/snapshot['binary_sha256']).with_suffix('.json')),
  replay_runner_sha256=sha(HERE/'snapshot_run.py'),replay_environment_source_sha256=sha(HERE/'build_run.py'),
  source_sha256=sha(Path(__file__)),cell_scopes=scopes,
  arithmetic_trust='Archived IBEX directed interval primitive kernel; exact rows/dual checked separately',
  no_compatible_extension_removed_by_snapshot=True,global_recovery_proved=False)

if __name__=='__main__':
 folder=HERE/'linear_relaxation'
 result=validate(folder/'graph_12_portcaps.tsv',folder/'snapshots_hex.json',folder/'snapshots_replayed.json',folder/'requests.tsv',folder/'selection.json')
 save(folder/'snapshot_validation.json',result)
 reports=[decode(json.loads((folder/f'lp_{cell["cell_id"]}.json').read_text())) for cell in result['cell_scopes']]
 save(folder/'summary.json',dict(snapshot_validation_sha256=sha(folder/'snapshot_validation.json'),cells=len(reports),
  exact_exclusions=sum(r['result']['status']=='EXACT_LINEAR_INFEASIBILITY' for r in reports),
  phase_one_objectives=[r['result']['numerical_phase_one_optimum'] for r in reports],
  exact_dual_margins=[r['result']['exact_dual']['exact_margin'] for r in reports],
  construction_seconds=sum(r['construction']['seconds'] for r in reports),
  numerical_lp_seconds=sum(r['result']['numerical_seconds'] for r in reports),
  numerical_feasibility_is_not_physical_compatibility=True,global_recovery_proved=False))
 print('Complete helper replay, canonical graph and eight original native scopes verified.',flush=True)
