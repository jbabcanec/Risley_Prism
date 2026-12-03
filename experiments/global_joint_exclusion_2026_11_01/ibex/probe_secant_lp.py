"""Three bounded coupled LP controls after the exact native OBBT outer cut.

Numerical status is not evidence. Every proposed infeasibility is checked by
the exact bounded dual; native promotion additionally requires a fresh replay
of the explicitly bound scope/interval chain.
"""
from pathlib import Path
from fractions import Fraction as F
import os,sys,argparse,json,math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
from linear_probe import *
import normalized_secant_native_graph as secant
DIRECTORY=HERE/'normalized_secant/lp_controls';TREE=HERE/'normalized_temporal/tree_quarter3'
def volume(b):return math.prod((F(y)-F(x) for x,y in b),start=F(1))

def prepare():
    DIRECTORY.mkdir(exist_ok=True)
    scope=decode(json.loads((TREE/'scope.json').read_text()))
    for name,digest in scope['bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed outercut scope dependency')
    a=HERE/'normalized_temporal/graph_12_matched.tsv';b=HERE/'normalized_secant/graph_12_matched.tsv'
    if not secant.base.verify(a) or not secant.verify(b):raise ValueError('Canonical graph failed')
    cells=json.loads((TREE/'cover55.json').read_text())['result']['frontier'];largest=min(cells,key=lambda c:(-volume(c['box']),c['id']))
    seed=scope['retained_seed'];selected=dict(seed=dict(id=3,box=seed,scope='whole original quarter3 after proved global beam/HC4/LP outer cuts'),
        frontier=dict(id=largest['id'],box=largest['box'],scope='one complete pending subtree; all other subtrees retained'))
    for name,keys in (('baseline',('seed',)),('secant',('seed','frontier'))):
        text='RISLEY_IBEX_REPLAY_V1 '+str(len(keys))+'\n'+''.join(str(selected[k]['id'])+' 1 '+' '.join(float(v).hex() for p in selected[k]['box'] for v in p)+'\n' for k in keys)
        (DIRECTORY/(name+'_requests.tsv')).write_text(text,encoding='utf8',newline='\n')
    manifest=dict(schema='bounded_secant_LP_control_selection.v1',cells=selected,original_full_native_cell=scope['original_full_native_cell'],
        source_sha256=sha(Path(__file__)),scope_sha256=sha(TREE/'scope.json'),tree_sha256=sha(TREE/'cover55.json'),
        graph_sha256={str(p.relative_to(ROOT)):sha(p) for p in (a,b)},candidate_or_truth_used=False,
        selection_rule='whole proved seed and largest exact-volume pending branch, tie by identifier',
        all_unselected_cells_retained=True,global_recovery_proved=False)
    save(DIRECTORY/'selection.json',manifest);print(json.dumps(dict(prepared=True,frontier_id=largest['id'],controls=3)),flush=True)

def search_controls():
    selected=decode(json.loads((DIRECTORY/'selection.json').read_text()))
    if selected['source_sha256']!=sha(Path(__file__)) or selected['scope_sha256']!=sha(TREE/'scope.json') or selected['tree_sha256']!=sha(TREE/'cover55.json'):raise ValueError('Changed selected native scope')
    summaries=[]
    for name,graph in (('baseline',HERE/'normalized_temporal/graph_12_matched.tsv'),('secant',HERE/'normalized_secant/graph_12_matched.tsv')):
        if not (secant.base.verify(graph) if name=='baseline' else secant.verify(graph)):raise ValueError('Graph theorem/canonical replay failed')
        snap_path=DIRECTORY/(name+'_snapshot.json');snap=json.loads(snap_path.read_text());requests=DIRECTORY/(name+'_requests.tsv')
        if snap['graph_sha256']!=sha(graph) or snap['graph_metadata_sha256']!=sha(graph.with_suffix('.json')) or snap['requests_sha256']!=sha(requests):raise ValueError('Changed snapshot binding')
        binary=HERE/'binaries'/snap['binary_sha256']
        if snap['binary_sha256']!='00fff12334c39cc61767f8e280534b39d348d9b74451eeb5f005230be36a6ba0' or sha(binary)!=snap['binary_sha256'] or sha(binary.with_suffix('.cpp'))!=snap['source_sha256']:raise ValueError('Changed snapshot runtime')
        operators,mapping,initial=expand_graph(graph)
        if operators!=snap['result']['operators'] or mapping!=snap['result']['original_mapping']:raise ValueError('Expanded operations changed')
        lines=requests.read_text().splitlines()[1:]
        if len(lines)!=len(snap['result']['events']):raise ValueError('Missing snapshot event')
        for event,line in zip(snap['result']['events'],lines):
            request=line.split();identity=int(request[0]);asked=[tuple(F(float.fromhex(x)) for x in request[2+2*j:4+2*j]) for j in range(18)]
            role='seed' if identity==3 else 'frontier';expected=selected['cells'][role]
            if identity!=event['id'] or identity!=expected['id'] or asked!=[tuple(F(float(x)) for x in p) for p in expected['box']]:raise ValueError('Native snapshot scope mismatch')
            if event['empty']:raise ValueError('Unexpected empty snapshot: independently replay before promotion')
            bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
            if len(bounds)!=len(initial) or len(event['node_bounds'])!=len(initial):raise ValueError('Helper dimension mismatch')
            for actual,declared,printed in zip(bounds,initial,event['node_bounds']):
                if tuple(map(F,printed))!=actual or actual[0]>actual[1] or (declared and not declared[0]<=actual[0]<=actual[1]<=declared[1]):raise ValueError('Invalid helper enclosure')
            if any(not a<=c<=d<=b for (a,b),(c,d) in zip(asked,bounds[:18])):raise ValueError('Native snapshot grew')
            rows,construction=construct(operators,bounds);result=search(rows,bounds,18)
            weights=[F(0)]*len(rows)
            for j,w in result['exact_dual']['active_weights']:weights[j]=F(w)
            if dual.digest(dual.exact_certificate(rows,bounds,weights))!=dual.digest(result['exact_dual']):raise ValueError('Exact dual did not rederive')
            report=dict(name=name,role=role,cell_id=identity,graph_sha256=sha(graph),graph_metadata_sha256=sha(graph.with_suffix('.json')),
                snapshot_sha256=sha(snap_path),selection_sha256=sha(DIRECTORY/'selection.json'),request_sha256=sha(requests),
                construction=construction,result=result,node_bounds_binding=dual.digest(bounds),
                source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'linear_probe.py',HERE/'linear_dual.py',HERE/'linear_relaxation_primitives.py',Path(secant.__file__))},
                graph_node_box_exact_dual_checked=True,native_promotion_requires_fresh_interval_and_composed_scope_replay=True,
                no_other_cells_removed=True,global_recovery_proved=False)
            save(DIRECTORY/(name+'_'+role+'.json'),report)
            summary=dict(graph=name,role=role,cell_id=identity,rows=len(rows),phase_one=result['numerical_phase_one_optimum'],exact_margin=str(result['exact_dual']['exact_margin']),status=result['status'],solve_seconds=result['numerical_seconds'])
            summaries.append(summary);print(json.dumps(summary),flush=True)
    save(DIRECTORY/'summary.json',dict(controls=summaries,total_solver_seconds=sum(v['solve_seconds'] for v in summaries),budget_seconds=55,global_recovery_proved=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');a=ap.parse_args()
    prepare() if a.prepare else search_controls()
