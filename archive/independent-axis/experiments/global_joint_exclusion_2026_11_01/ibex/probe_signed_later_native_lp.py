"""Bounded full-record McCormick controls on proved necessary native boxes.

The completed native batch, including its original full label scopes, is the
only starting restriction. Numerical LP status never excludes a native cell.
Every helper is freshly replayed and every proposed dual is checked exactly.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import argparse,json,math,sys,os

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(HERE),str(HERE.parent/'cover')]
from linear_probe import *
import verify_signed_later_native_batch as native
import snapshot_validation_temporal as interval
import normalized_temporal_native_graph as optical

D=HERE/'signed_later_native512/lp3'
CERT=HERE/'signed_later_native512/certificate.json'
NATIVE_SHA='800793b0afa975af03bc19eb6ae7b4763863382b38c00cd9dffeee2ac3ea8ce9'
CONTROLS_SHA='78c6ab696a6140afa24724160fdf5047bc90e94959ecb22d792b6a641684003d'
GRAPH=HERE/'normalized_temporal/graph_200.tsv'
GRAPH_SHA='db365b39a440df6864081849af24f5c379730be090b55e84282d6253d0462a8d'
_CACHE={}


def volume(box):return math.prod((F(b)-F(a) for a,b in box),start=F(1))


def context():
    if not isinstance(NATIVE_SHA,str) or not isinstance(CONTROLS_SHA,str):raise ValueError('Completed native receipt is not pinned')
    controls_path=CERT.with_name('certificate_controls.json')
    if sha(CERT)!=NATIVE_SHA or sha(controls_path)!=CONTROLS_SHA:raise ValueError('Changed completed native receipt')
    proof=decode(json.loads(CERT.read_text()));controls=json.loads(controls_path.read_text())
    key,selected,bindings=native.current_key()
    if key!=proof['dependency_binding'] or dual.digest(bindings)!=dual.digest(proof['input_and_source_hashes']):
        raise ValueError('Completed native scope no longer has its current full dependencies')
    if (proof['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or proof['all_processed_contractions_freshly_executed'] is not True or
        proof['original18_native_scope_preserved_by_composed_necessary_bounds'] is not True or proof['global_recovery_proved'] is not False):
        raise ValueError('Wrong completed native scope')
    if (controls['status']!='PASS' or controls['proof_sha256']!=NATIVE_SHA or controls['source_sha256']!=sha(Path(native.__file__)) or
        controls['serialized_proof'] is not True or controls['cache_return_mutation_rejected'] is not True):
        raise ValueError('Native completion controls changed')
    if sha(GRAPH)!=GRAPH_SHA:raise ValueError('Changed full-record graph')
    paths=(Path(__file__),HERE/'linear_probe.py',HERE/'linear_dual.py',HERE/'linear_relaxation_primitives.py',
        HERE/'snapshot_validation_temporal.py',HERE/'snapshot_run.py',HERE/'build_run.py',CERT,controls_path,GRAPH,GRAPH.with_suffix('.json'))
    bindings=dict(bindings);bindings.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    return dual.digest(bindings),proof,selected,bindings


def build_selection():
    key,proof,cohort,bindings=context()
    if key in _CACHE:return deepcopy(_CACHE[key])
    retained={r['id']:r for r in proof['retained_selected_boxes']}
    original={c['id']:c for c in cohort['cells']}
    candidates=[]
    for identity in range(1,65):
        if identity not in retained:continue
        box=tuple(tuple(F(float.fromhex(v)) for v in p) for p in retained[identity]['box_hex'])
        before=volume(original[identity]['box']);ratio=volume(box)/before if before else F(0)
        candidates.append((ratio,identity,box))
    chosen=[];keys=set()
    for ratio,identity,box in sorted(candidates):
        row=original[identity]
        if row['native_key'] in keys:continue
        keys.add(row['native_key']);full=tuple(tuple(map(F,p)) for p in row['full_original_native_cell'])
        exact=tuple((max(a,c),min(b,d)) for (a,b),(c,d) in zip(full,box))
        if len(exact)!=18 or any(a>b for a,b in exact):raise ValueError('Unexpected empty proved original-label intersection')
        chosen.append(dict(id=identity,native_key=row['native_key'],phase=row['phase'],
            full_original_native_cell=full,completed_batch_necessary_box=box,exact_native_cell=exact,
            box=tuple(native.selection.outward(p) for p in exact),relative_contracted_native_volume=ratio))
        if len(chosen)==3:break
    if len(chosen)!=3:raise ValueError('Three distinct retained native keys required')
    final,*_=context()
    if final!=key:raise ValueError('Native LP scope changed during selection')
    result=dict(schema='completed_signed_later384_256_fullrecord_LP_selection.v1',cells=chosen,
        native_certificate_sha256=NATIVE_SHA,native_controls_sha256=CONTROLS_SHA,dependency_binding=key,
        source_and_artifact_hashes=bindings,
        selection_rule='three distinct native keys with smallest exact retained/input box-volume ratio among the first64 full-record controls; ties by native cohort ID',
        input_label_scope='full original native labels, composed only with completed necessary amplitude/beam/interval restrictions',
        selected_boxes_are_not_assumed_calibrations=True,all_unselected_labels_retained=True,
        candidate_used=False,generating_truth_read=False,global_recovery_proved=False)
    _CACHE[key]=deepcopy(result);return deepcopy(result)


def prepare():
    if D.exists():raise FileExistsError(D)
    selected=build_selection();D.mkdir(parents=True)
    save(D/'selection.json',selected)
    text='RISLEY_IBEX_REPLAY_V1 3\n'+''.join(str(c['id'])+' 1 '+' '.join(float(v).hex() for p in c['box'] for v in p)+'\n' for c in selected['cells'])
    (D/'requests.tsv').write_text(text,encoding='utf8',newline='\n')
    print(json.dumps(dict(prepared=True,ids=[c['id'] for c in selected['cells']],selection_sha256=sha(D/'selection.json'))),flush=True)


def search_controls(limit=1,seconds=18,offset=0):
    if not 0<=offset<3 or not 1<=limit<=3-offset or not 0<seconds<=18:raise ValueError('At most3 controls and54 total solver seconds')
    initial,_,_,bindings=context();selected=decode(json.loads((D/'selection.json').read_text()))
    if dual.digest(selected)!=dual.digest(build_selection()):raise ValueError('LP selection no longer rederives')
    if not optical.verify(GRAPH):raise ValueError('Full original-prior native graph does not reconstruct')
    snapshot_path=D/'snapshot.json';snapshot=json.loads(snapshot_path.read_text());requests=D/'requests.tsv'
    fresh=interval.live_replay(GRAPH,requests)
    operators,mapping,declared=expand_graph(GRAPH)
    for report in (snapshot,fresh):
        for field,value in (('graph_sha256',sha(GRAPH)),('graph_metadata_sha256',sha(GRAPH.with_suffix('.json'))),
            ('requests_sha256',sha(requests)),('binary_sha256',interval.TRUSTED_BINARY),('source_sha256',interval.TRUSTED_SOURCE)):
            if report[field]!=value:raise ValueError('Changed snapshot graph/request/runtime binding: '+field)
        binary=HERE/'binaries'/report['binary_sha256']
        if sha(binary)!=report['binary_sha256'] or sha(binary.with_suffix('.cpp'))!=report['source_sha256'] or json.loads(binary.with_suffix('.json').read_text())!=report['build']:
            raise ValueError('Changed archived helper runtime')
        if report['result']['operators']!=operators or report['result']['original_mapping']!=mapping:
            raise ValueError('Expanded graph helper semantics changed')
    if fresh['result']['events']!=snapshot['result']['events']:raise ValueError('Every helper must match actual fresh archived execution')
    events=snapshot['result']['events'];lines=requests.read_text().splitlines()
    if len(events)!=3 or lines[0]!='RISLEY_IBEX_REPLAY_V1 3' or len(lines)!=4:raise ValueError('Incomplete native helper batch')
    summaries=[]
    for event,line,cell in list(zip(events,lines[1:],selected['cells']))[offset:offset+limit]:
        words=line.split();asked=tuple(tuple(F(float.fromhex(v)) for v in words[2+2*j:4+2*j]) for j in range(18))
        if len(words)!=38 or int(words[0])!=cell['id'] or event['id']!=cell['id'] or words[1]!='1':raise ValueError('Changed native request identity')
        if asked!=tuple(tuple(map(F,p)) for p in cell['box']):raise ValueError('Native request differs from proved necessary box')
        if event['empty']:raise ValueError('Unexpected empty helper: use separate interval proof route')
        bounds=tuple(tuple(F(float.fromhex(v)) for v in p) for p in event['node_bounds_hex'])
        if len(bounds)!=len(declared) or len(event['node_bounds'])!=len(declared):raise ValueError('Incomplete helper enclosure')
        for actual,prior,printed in zip(bounds,declared,event['node_bounds']):
            if actual[0]>actual[1] or actual!=tuple(map(F,printed)) or (prior and not prior[0]<=actual[0]<=actual[1]<=prior[1]):
                raise ValueError('Changed or invalid helper endpoints')
        if bounds[:18]!=tuple(tuple(map(F,p)) for p in event['contracted']) or any(not a<=c<=d<=b for (a,b),(c,d) in zip(asked,bounds[:18])):
            raise ValueError('Native helper scope escaped requested outer box')
        output=D/f"lp_{cell['id']}.json"
        if output.exists():raise FileExistsError(output)
        print(json.dumps(dict(stage='construct_exact_rows',cell_id=cell['id'],variables=len(bounds))),flush=True)
        rows,construction=construct(operators,bounds);result=search(rows,bounds,seconds)
        weights=[F(0)]*len(rows)
        for j,w in result['exact_dual']['active_weights']:weights[j]=F(w)
        if dual.digest(dual.exact_certificate(rows,bounds,weights))!=dual.digest(result['exact_dual']):raise ValueError('Exact dual failed full reconstruction')
        final,*_=context()
        if final!=initial:raise ValueError('Current LP scope/primitives changed during run')
        report=dict(schema='current_signed_later384_256_fullrecord_LP_control.v1',cell_id=cell['id'],native_key=cell['native_key'],phase=cell['phase'],
            full_original_native_cell=cell['full_original_native_cell'],exact_necessary_native_cell=cell['exact_native_cell'],original_outward_request=asked,
            native_certificate_sha256=NATIVE_SHA,selection_sha256=sha(D/'selection.json'),snapshot_sha256=sha(snapshot_path),
            requests_sha256=sha(requests),graph_sha256=sha(GRAPH),graph_metadata_sha256=sha(GRAPH.with_suffix('.json')),
            complete_fresh_helper_replay=True,exact_node_bounds_binding=dual.digest(bounds),construction=construction,result=result,
            native_dependency_binding=initial,graph_node_box_exact_dual_reconstructed=True,
            input_and_source_hashes=bindings,
            all_other_original_labels_retained=True,native_promotion_requires_final_independent_consumer=True,global_recovery_proved=False)
        save(output,report)
        summary=dict(cell_id=cell['id'],rows=len(rows),build_seconds=construction['seconds'],solve_seconds=result['numerical_seconds'],
            numerical_phase_one=result['numerical_phase_one_optimum'],exact_margin=str(result['exact_dual']['exact_margin']),status=result['status'])
        summaries.append(summary);print(json.dumps(summary),flush=True)
    save(D/f'summary_{offset}_{limit}.json',dict(controls=summaries,solver_budget_seconds=seconds*limit,no_OBBT_repetition=True,global_recovery_proved=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--limit',type=int,default=1);p.add_argument('--offset',type=int,default=0);p.add_argument('--seconds',type=float,default=18);a=p.parse_args()
    prepare() if a.prepare else search_controls(a.limit,a.seconds,a.offset)
