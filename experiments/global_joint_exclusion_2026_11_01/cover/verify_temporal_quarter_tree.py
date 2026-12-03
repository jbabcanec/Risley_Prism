"""Fresh exact-scope and interval replay of the partial native quarter3 tree.

The chain is original native quarter cell -> proved global beam cut -> full
helper HC4 replay -> exact LP bound -> closed branch cover. All frontier cells
remain unresolved. Neither completion nor global recovery is inferred.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,subprocess,os,math
HERE=Path(__file__).resolve().parent;IBEX=HERE.parent/'ibex';ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(IBEX))
import verify_linear_probe_temporal as lp
from verify_cover import graph_contract,audit_events,load_prefix,hexbox,sha
from verify_chain import check_binary,check_replay,local
PINNED_BINARY='7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f'

def volume(b):return math.prod((F(hi)-F(lo) for lo,hi in b),start=F(1))

def derive():
    base=IBEX/'temporal_lp3';directory=IBEX/'normalized_temporal/tree_quarter3';graph=directory.parent/'graph_12_matched.tsv'
    scope=lp.decode(json.loads((directory/'scope.json').read_text()))
    for name,digest in scope['bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed outercut dependency: '+name)
    # Mandatory fresh pinned snapshot execution and every exact objective row.
    proof=lp.verify(graph,base/'snapshot.json',base/'snapshot_replayed.json',base/'requests.tsv',base/'selection.json',base/'objective3/lp_3.json')
    frozen=lp.decode(json.loads((base/'objective3/replayed.json').read_text()))
    if lp.dual.digest(proof)!=lp.dual.digest(frozen):raise ValueError('Exact LP replay changed')
    for key in ('original_full_native_cell','original_exact_native_cell','original_outward_request','hc4_native_box','coordinate_proofs','global_beam_complement_proved_incompatible'):
        if lp.dual.digest(scope[key])!=lp.dual.digest(proof[key]):raise ValueError('Original scope/outercut changed: '+key)
    if proof['cell_id']!=3 or proof['exact_linear_exclusion'] or scope['global_recovery_proved'] is not False:raise ValueError('Unexpected outercut scope/status')
    seed=tuple(tuple(F(v) for v in p) for p in proof['after_exact_lp'])
    if lp.dual.digest(scope['retained_seed'])!=lp.dual.digest(seed):raise ValueError('Seed not the exact retained LP enclosure')
    seed_text='RISLEY_IBEX_FRONTIER_V1 2 1\n1 '+' '.join(float(v).hex() for p in seed for v in p)+'\n'
    if (directory/'seed.tsv').read_text()!=seed_text or sha(directory/'seed.tsv')!=scope['seed_sha256']:raise ValueError('Seed bytes changed')
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    prior,target,binding=graph_contract(graph,discovery/'record.json',discovery/'candidate.json')
    run=json.loads((directory/'cover55.json').read_text());strategy,slices=check_binary(run)
    if run['binary_sha256']!=PINNED_BINARY or strategy!='dag_hc4':raise ValueError('Unaudited contractor')
    if run['status']!='completed' or run['result']['mode']!='cover':raise ValueError('Tree process did not complete cleanly')
    if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph changed')
    if run['resume_sha256']!=sha(directory/'seed.tsv') or local(run['command'][7]).read_text()!=seed_text:raise ValueError('Executed seed changed')
    events,ignored=load_prefix(directory/'cover55.cover.jsonl')
    if ignored:raise ValueError('Incomplete tree event')
    state=audit_events(prior,target,events,run['result'],{1:seed},2)
    request_text='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(x).hex() for p in e['input'] for x in p)+'\n' for e in events)
    requests=directory/'replay_inputs.tsv'
    if requests.read_text()!=request_text:raise ValueError('Replay requests differ from entire tree')
    replay=json.loads((directory/'replay.json').read_text());check_replay(events,replay,run,graph,strategy,slices,request_text.encode())
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime';manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    def linux(path):
        path=Path(path).resolve();s=path.as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
    command=[linux(IBEX/'binaries'/PINNED_BINARY),linux(graph),'replay','1','120',str(len(events)),'',linux(requests),strategy,slices]
    if os.name=='nt':command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command];env=None
    else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
    fresh=subprocess.run(command,env=env,capture_output=True,text=True,timeout=150)
    if fresh.returncode or json.loads(fresh.stdout).get('events')!=replay['result']['events']:raise ValueError('Fresh interval execution disagrees with saved events')
    for name,digest in scope['bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Outercut input changed during replay')
    pending=state['pending'];remaining=sum(map(volume,pending.values()),F(0))
    paths=[Path(__file__),Path(lp.__file__),HERE/'verify_cover.py',HERE/'verify_chain.py',directory/'scope.json',directory/'cover55.json',directory/'cover55.cover.jsonl',directory/'replay.json',requests,directory/'seed.tsv']
    sources=dict(json.loads(graph.with_suffix('.json').read_text())['source_hashes'])
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    return dict(schema='risley.replayed_temporal_quarter_cell_cover.v1',status='CERTIFIED_PARTIAL_NATIVE_CELL_EXCLUSION' if pending else 'CERTIFIED_NATIVE_CELL_COVER',
        cell_id=3,fine_key=1971505980,quarter_phase=5,original_full_native_cell=proof['original_full_native_cell'],
        global_beam_complement_proved_incompatible=proof['global_beam_complement_proved_incompatible'],
        complete_exact_LP_outercut_replayed=True,original_native_scope_preserved_by_composed_necessary_cuts=True,
        every_helper_freshly_replayed=True,every_tree_contraction_freshly_replayed=True,closed_subdivision_and_full_frontier_verified=True,
        source_hashes=sources,binding=binding,outercut_bindings=scope['bindings'],binary_sha256=PINNED_BINARY,
        nodes=len(events),excluded_leaves=len(state['excluded']),splits=state['splits'],frontier_count=len(pending),next_id=state['next_id'],
        frontier=[dict(id=i,box_hex=hexbox(b)) for i,b in sorted(pending.items())],
        outer_frontier_volume_ratio_to_original_cell=str(remaining/volume(proof['original_full_native_cell'])),
        outer_frontier_volume_ratio_to_LP_seed=str(remaining/volume(seed)),
        volume_is_probability=False,frontier_cells_are_not_compatibility_witnesses=True,
        complete_original_cell_exclusion=not pending and not state['covered'],global_recovery_proved=False,
        all_unselected_cells_retained=True,arithmetic_trust='Archived IBEX directed interval primitives; exact rational LP and closed cover reconstruction')

def verify(certificate):
    try:return lp.dual.digest(derive())==lp.dual.digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError,subprocess.SubprocessError):return False

if __name__=='__main__':
    path=IBEX/'normalized_temporal/tree_quarter3/certificate.json'
    if path.exists():raise FileExistsError(path)
    result=derive();lp.save(path,result)
    print(json.dumps({k:result[k] for k in ('status','nodes','frontier_count','complete_original_cell_exclusion','global_recovery_proved')}),flush=True)
