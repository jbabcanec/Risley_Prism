"""Compose proved native-angle/beam bounds with complete live DAG replay.

Only individually verified empty selected labels are removed. The complete
signed predecessor is pinned; every unselected label remains implicit in it.
The interval kernel is explicitly trusted, while scope, selections and closed
box intersections are reconstructed with exact rational endpoints.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import json,sys,os,subprocess
HERE=Path(__file__).resolve().parent;IBEX=HERE.parent/'ibex';ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(IBEX))
import signed_later_native_selection as selection
import normalized_temporal_native_graph as optical
from verify_cover import graph_contract,audit_events,load_prefix,box,hexbox,sha
from verify_chain import check_binary,local
from check_sampled_sign_cones import decode,encode
from linear_dual import digest
D=IBEX/'signed_later_native512'
BINARY='7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f'
SELECTION_SHA='50aed876105ebd570d9e1a36084f414981fa041ed93ade42b71b75cfe5708699'
SELECTOR_SHA='ba7525abf303a1e796ede440aba58929d958b199d3d97711b999eeb57e58ed86'
GRAPHS=(('sparse512_100',512,'graph_12_matched.tsv','8ccde58d166787971c5454a8a16b777ce279b8dd0833e898f3dce9b682626879'),
        ('full200_64_100',64,'graph_200.tsv','db365b39a440df6864081849af24f5c379730be090b55e84282d6253d0462a8d'))
_CACHE={}

def current_key():
    if sha(D/'selection.json')!=SELECTION_SHA or sha(Path(selection.__file__))!=SELECTOR_SHA:raise ValueError('Changed audited native selection')
    selected=decode(json.loads((D/'selection.json').read_text()))
    # The signed optical lower-bound proof has descendants beyond the zero-
    # reference upper proof. Always enter the selector's complete ancestor
    # gate, including on a cached successful batch, rather than checking only
    # the flattened metadata maps here.
    context_key,_=selection.context()
    if context_key!=selected['dependency_binding']:raise ValueError('Full signed/zero/angle ancestry changed')
    bindings={}
    for field in ('source_hashes','artifact_hashes'):
        for name,value in selected[field].items():
            path=ROOT/name
            if sha(path)!=value:raise ValueError('Changed native selection dependency: '+name)
            bindings[str(path.relative_to(ROOT))]=value
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    paths=[Path(__file__),Path(selection.__file__),Path(optical.__file__),HERE/'verify_cover.py',HERE/'verify_chain.py',D/'selection.json',
        runtime/'dependency_manifest.json',runtime/'unpacked/opt/libibex/2.7.4/lib/libibex.so',IBEX/'binaries'/BINARY,(IBEX/'binaries'/BINARY).with_suffix('.json'),(IBEX/'binaries'/BINARY).with_suffix('.cpp')]
    for name,count,filename,expected in GRAPHS:
        graph=IBEX/'normalized_temporal'/filename
        if sha(graph)!=expected:raise ValueError('Changed audited native graph bytes')
        meta=json.loads(graph.with_suffix('.json').read_text())
        for source,value in meta['source_hashes'].items():
            if sha(ROOT/source)!=value:raise ValueError('Changed native optical theorem source')
            bindings[source]=value
        paths.extend((graph,graph.with_suffix('.json'),D/(name+'.json'),D/(name+'.cover.jsonl'),D/('requests512.tsv' if count==512 else 'requests64.tsv')))
    bindings.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    return digest(bindings),selected,bindings

def live_events(graph,events,strategy,slices):
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime';manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    text='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    import tempfile
    def linux(path):
        s=Path(path).resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
    with tempfile.TemporaryDirectory(prefix='native_batch_replay_',dir=D) as temporary:
        request=Path(temporary)/'inputs.tsv';request.write_text(text,encoding='utf8',newline='\n')
        command=[linux(IBEX/'binaries'/BINARY),linux(graph),'replay','1','120',str(len(events)),'',linux(request),strategy,slices]
        if os.name=='nt':command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command];env=None
        else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
        p=subprocess.run(command,env=env,capture_output=True,text=True,timeout=150)
        if p.returncode:raise ValueError('Live interval batch replay failed: '+p.stderr[-1000:])
        fresh=json.loads(p.stdout)
    expected=[]
    for e in events:
        row={k:e[k] for k in ('id','empty')}
        if not e['empty']:row['contracted']=e['contracted']
        expected.append(row)
    if fresh.get('mode')!='replay' or fresh.get('events')!=expected:raise ValueError('Actual archived interval execution differs from logged native batch')
    return digest(expected)

def derive():
    initial,selected,bindings=current_key()
    if initial in _CACHE:return deepcopy(_CACHE[initial])
    selection_proof=selection.verify_selection(selected)
    if selected['count']!=512 or len(selected['cells'])!=512:raise ValueError('Wrong selected batch size')
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';candidate=record.with_name('candidate.json')
    cells={c['id']:c for c in selected['cells']};retained={i:box([list(p) for p in c['box']]) for i,c in cells.items()};excluded={};batches=[]
    for name,count,filename,expected in GRAPHS:
        graph=IBEX/'normalized_temporal'/filename
        if not optical.verify(graph):raise ValueError('Full native graph theorem/canonical reconstruction failed')
        prior,target,graph_binding=graph_contract(graph,record,candidate)
        run=json.loads((D/(name+'.json')).read_text());strategy,slices=check_binary(run)
        if run['status']!='completed' or run['result']['mode']!='sweep' or run['binary_sha256']!=BINARY:raise ValueError('Wrong native batch/runtime')
        request=D/('requests512.tsv' if count==512 else 'requests64.tsv');text=selection.request_text(selected,None if count==512 else count)
        if request.read_text()!=text or run['resume_sha256']!=sha(request) or local(run['command'][7]).read_text()!=text:raise ValueError('Executed native request differs from exact selected scope')
        if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph changed')
        events,ignored=load_prefix(D/(name+'.cover.jsonl'))
        if ignored:raise ValueError('Truncated native batch event')
        initial_cells={c['id']:box([list(p) for p in c['box']]) for c in selected['cells'][:count]}
        state=audit_events(prior,target,events,run['result'],initial_cells,513)
        if state['splits'] or state['covered']:raise ValueError('This proof protocol only contracts/excludes whole selected labels')
        event_binding=live_events(graph,events,strategy,slices)
        for i in state['excluded']:excluded.setdefault(i,[]).append(name);retained.pop(i,None)
        for i,b in state['pending'].items():
            if i not in retained:continue
            intersection=tuple((max(a,c),min(z,d)) for (a,z),(c,d) in zip(retained[i],b))
            if any(a>z for a,z in intersection):excluded.setdefault(i,[]).append('intersection_of_verified_necessary_boxes');retained.pop(i,None)
            else:retained[i]=intersection
        batches.append(dict(name=name,requested=count,processed=len(events),excluded=len(state['excluded']),remaining=len(state['pending']),
            graph_binding=graph_binding,live_event_binding=event_binding,complete_processed_event_replay=True))
    final,_,final_bindings=current_key()
    if final!=initial or final_bindings!=bindings:raise ValueError('A scope/runtime dependency changed during full native replay')
    proof=json.loads((IBEX/'global_magnitude/signed_later384_256_full.independent.json').read_text());remaining_count=proof['remaining_labelled_phase_grid_cells']-len(excluded)
    result=dict(schema='verified_later384_256_signed_native_interval_batch.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        selection_proof=selection_proof,dependency_binding=initial,input_and_source_hashes=bindings,
        predecessor_signed_certificate_sha256=selection.SIGNED_SHA,original_record_sha256=sha(record),
        original18_native_scope_preserved_by_composed_necessary_bounds=True,all_full_physical_prism_orders_preserved=True,
        necessary_amplitude_and_zero_face_bounds_replayed=True,all_processed_contractions_freshly_executed=True,
        batches=batches,selected_labels=512,excluded_label_count=len(excluded),
        excluded_labels=[dict(id=i,native_key=cells[i]['native_key'],phase=cells[i]['phase'],reasons=excluded[i]) for i in sorted(excluded)],
        retained_selected_boxes=[dict(id=i,native_key=cells[i]['native_key'],phase=cells[i]['phase'],box_hex=hexbox(b)) for i,b in sorted(retained.items())],
        all_unselected_and_unprocessed_signed_labels_retained=True,unselected_labels_retained=selected['unselected_labels_retained'],
        remaining_label_count_over_pinned_signed_predecessor=remaining_count,
        combined_excluded_label_count_over_original_prior=proof['combined_excluded_labelled_phase_grid_cells']+len(excluded),
        total_original_labelled_phase_grid_cells=proof['total_original_labelled_phase_grid_cells'],
        remaining_boxes_are_not_compatibility_witnesses=True,geometry_is_not_probability=True,
        proof_scope='Only the listed complete depth2/eighth/wedge labels are removed; all other original native parameters and labels remain',
        arithmetic_trust='Archived IBEX directed interval kernel; exact rational native scope/box composition; independent exact signed-amplitude and zero-reference prerequisites',
        global_recovery_proved=False)
    if result['combined_excluded_label_count_over_original_prior']+remaining_count!=result['total_original_labelled_phase_grid_cells']:raise ValueError('Original cover conservation failed')
    _CACHE[initial]=deepcopy(result);return deepcopy(result)

def verify(certificate):
    try:return digest(derive())==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError,subprocess.SubprocessError):return False

if __name__=='__main__':
    output=D/'certificate.json'
    if output.exists():raise FileExistsError(output)
    result=derive();output.write_text(json.dumps(result,default=encode,indent=2)+'\n')
    if not verify(decode(json.loads(output.read_text()))):raise AssertionError('Serialized complete batch proof failed')
    rejected=[]
    for name,mutate in (
        ('wrong_native_label',lambda x:(x['excluded_labels'] or x['retained_selected_boxes'])[0].update(phase=(x['excluded_labels'] or x['retained_selected_boxes'])[0]['phase']^1)),
        ('missing_selected_label',lambda x:(x['retained_selected_boxes'] or x['excluded_labels']).pop()),
        ('false_global_recovery',lambda x:x.update(global_recovery_proved=True)),
        ('wrong_global_count',lambda x:x.update(remaining_label_count_over_pinned_signed_predecessor=x['remaining_label_count_over_pinned_signed_predecessor']-1))):
        changed=deepcopy(result);mutate(changed)
        if verify(changed):raise AssertionError('Accepted corrupted native proof: '+name)
        rejected.append(name)
    exposed=derive();exposed['global_recovery_proved']=True
    if derive()['global_recovery_proved']:raise AssertionError('Caller mutation poisoned proof cache')
    controls=dict(status='PASS',serialized_proof=True,negative_controls=rejected,cache_return_mutation_rejected=True,
        proof_sha256=sha(output),source_sha256=sha(Path(__file__)),global_recovery_proved=False)
    (D/'certificate_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','excluded_label_count','remaining_label_count_over_pinned_signed_predecessor','global_recovery_proved')}),flush=True)

