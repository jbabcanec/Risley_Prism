"""Promote only complete native-label trees after fresh interval execution.

Unprocessed and unfinished roots are retained in their entirety. Each root
is reconstructed from the original priors and completed necessary cuts.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,argparse,subprocess,os,tempfile
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex'),str(HERE)]
import risley_lattice.validated_arithmetic
import current_native_branch_selection as selection
import normalized_temporal_native_graph as optical
from check_sampled_sign_cones import encode,decode
from verify_cover import graph_contract,audit_events,load_prefix,sha
from verify_chain import check_binary,local
from verify_signed_later_native_batch import live_events
from linear_dual import digest

GRAPH=BASE/'ibex/normalized_temporal/graph_200.tsv'
GRAPH_SHA='db365b39a440df6864081849af24f5c379730be090b55e84282d6253d0462a8d'
_CACHE={}
BINARY='a186ad175ee5e67a425f891177c843bf1b439b1dd10bfc09614bd2840c83024f'


def validate_parents(events,root):
    parents={root:0}
    for event in events:
        if event['id'] not in parents or type(event.get('parent')) is not int or event['parent']!=parents[event['id']]:
            raise ValueError('Helper inheritance differs from the exact native split tree')
        if event['action']=='split':
            for child in event['children']:
                if child in parents:raise ValueError('Repeated inherited child')
                parents[child]=event['id']


def live_tree(graph,events,strategy,slices):
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    text='RISLEY_IBEX_TREE_REPLAY_V1 '+str(len(events))+'\n'+''.join(
        str(e['id'])+' '+str(e['parent'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    def linux(path):
        s=Path(path).resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
    with tempfile.TemporaryDirectory(prefix='inherited_tree_replay_',dir=BASE/'ibex') as directory:
        request=Path(directory)/'tree.tsv';request.write_text(text,encoding='utf8',newline='\n')
        command=[linux(BASE/'ibex/binaries'/BINARY),linux(graph),'tree_replay','1','120',str(len(events)),'',linux(request),strategy,slices]
        if os.name=='nt':command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command];env=None
        else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
        process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=150)
        if process.returncode:raise ValueError('Inherited helper replay failed: '+process.stderr[-1200:])
        fresh=json.loads(process.stdout)
    expected=[]
    for event in events:
        item={k:event[k] for k in ('id','parent','empty')}
        if not event['empty']:item['contracted']=event['contracted']
        expected.append(item)
    if fresh['mode']!='tree_replay' or fresh['events']!=expected:raise ValueError('Fresh inherited helper tree differs')
    return digest(expected)


def current(directory):
    directory=Path(directory).resolve();selected=decode(json.loads((directory/'selection.json').read_text()))
    if not selection.verify(selected):raise ValueError('Native root selection does not reconstruct')
    summary=json.loads((directory/'run_summary.json').read_text())
    if summary['selection_sha256']!=sha(directory/'selection.json') or summary['graph_sha256']!=GRAPH_SHA:raise ValueError('Wrong native batch inputs')
    runners=[BASE/'ibex/run_retained_native_branches_v2.py']
    if summary['source_sha256'] not in [sha(p) for p in runners]:raise ValueError('Changed batch source')
    if summary['processed']!=len(summary['reports']) or summary['processed']>selected['count']:raise ValueError('Invalid processed prefix')
    bindings=dict(selected['input_and_source_hashes'])
    import make_retained_helper_source_v2 as generator
    source=BASE/'ibex/retained_helper_cover_v2.cpp'
    if source.read_text()!=generator.make():raise ValueError('Inherited-helper source differs from audited primitive transformation')
    old=generator.SOURCE.read_text();new=source.read_text()
    start='  Interval image(';end='  std::vector<Interval> evaluate('
    if old[old.index(start):old.index(end)]!=new[new.index(start):new.index(end)]:raise ValueError('Interval primitive semantics changed')
    paths=[Path(__file__),source,Path(generator.__file__),generator.SOURCE,BASE/'ibex/build_retained_helper_v2.py',GRAPH,GRAPH.with_suffix('.json'),HERE/'verify_cover.py',HERE/'verify_chain.py',HERE/'verify_signed_later_native_batch.py',
           *runners,directory/'selection.json',directory/'run_summary.json']
    meta=json.loads(GRAPH.with_suffix('.json').read_text());bindings.update(meta['source_hashes'])
    if sha(GRAPH)!=GRAPH_SHA:raise ValueError('Changed canonical native graph')
    completed=[];cells={c['id']:c for c in selected['cells']};seen=set()
    for row in summary['reports']:
        cid=row['id']
        if cid in seen or cid not in cells:raise ValueError('Repeated or unknown processed root')
        seen.add(cid);cell=cells[cid]
        runpath=directory/f'cell_{cid}.json';run=json.loads(runpath.read_text());result=run['result']
        if row['complete']!=bool(result and result['complete_cover']):raise ValueError('Changed proposed closure status')
        paths.append(runpath)
        if row['complete']:
            completed.append((cell,run))
            paths.extend((directory/f'cell_{cid}.tsv',directory/f'cell_{cid}.cover.jsonl'))
    binary=BASE/'ibex/binaries/a186ad175ee5e67a425f891177c843bf1b439b1dd10bfc09614bd2840c83024f'
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    paths.extend((binary,binary.with_suffix('.cpp'),binary.with_suffix('.json'),runtime/'dependency_manifest.json',runtime/'unpacked/opt/libibex/2.7.4/lib/libibex.so'))
    bindings.update({str(p.relative_to(ROOT)):sha(p) for p in paths});selection.current.completed.check(bindings)
    return digest(bindings),selected,completed,bindings


def derive(directory):
    directory=Path(directory).resolve();initial,selected,completed,bindings=current(directory)
    if initial in _CACHE:return deepcopy(_CACHE[initial])
    if not optical.verify(GRAPH):raise ValueError('Canonical full-observation graph reconstruction failed')
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    prior,target,graph_binding=graph_contract(GRAPH,record,record.with_name('candidate.json'))
    excluded=[];trees=[];arithmetic=[]
    for cell,run in completed:
        cid=cell['id'];request=directory/f'cell_{cid}.tsv'
        expected='RISLEY_IBEX_FRONTIER_V1 513 1\n'+str(cid)+' '+' '.join(float(v).hex() for p in cell['box'] for v in p)+'\n'
        strategy,slices=check_binary(run)
        if (run['status']!='completed' or run['result']['mode']!='cover' or run['result'].get('helper_state_retained') is not True or run['binary_sha256']!=BINARY or run['graph_sha256']!=GRAPH_SHA or
            run['resume_sha256']!=sha(request) or request.read_text()!=expected or local(run['command'][7]).read_text()!=expected or
            sha(local(run['command'][1]))!=GRAPH_SHA or run['selection_sha256']!=sha(directory/'selection.json')):raise ValueError('Changed native tree scope')
        events,ignored=load_prefix(directory/f'cell_{cid}.cover.jsonl')
        if ignored:raise ValueError('Truncated complete native tree')
        root=tuple(tuple(F(v) for v in pair) for pair in cell['box'])
        state=audit_events(prior,target,events,run['result'],{cid:root},513)
        if state['pending'] or state['covered'] or not run['result']['complete_cover']:raise ValueError('Label is not wholly excluded')
        validate_parents(events,cid)
        arithmetic.append(dict(id=cid,count=len(events),binding=live_tree(GRAPH,events,strategy,slices)))
        live_events(GRAPH,events[:1],strategy,slices)
        excluded.append(dict(id=cid,native_key=cell['native_key'],phase=cell['phase']))
        trees.append(dict(id=cid,visited=len(events),splits=state['splits'],empty_terminal_leaves=len(state['excluded']),pending=0))
    if current(directory)[0]!=initial:raise ValueError('Native proof dependency changed during replay')
    proof=dict(schema='freshly_replayed_inherited_helper_native_trees.v2',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        excluded_labels=excluded,excluded_label_count=len(excluded),trees=trees,arithmetic_batches=arithmetic,
        original_unknown_parameters=18,original_full_native_label_scope_preserved=True,
        helper_enclosures_inherited_only_from_verified_parent=True,helper_bounds_not_independent_physical_unknowns=True,
        all_other_labels_retained=True,unfinished_roots_retained_in_full=True,complete_trees_freshly_replayed=True,
        graph_binding=graph_binding,dependency_binding=initial,input_and_source_hashes=bindings,
        selection_sha256=sha(directory/'selection.json'),global_recovery_proved=False)
    _CACHE[initial]=deepcopy(proof);return deepcopy(proof)


def verify(directory,proof):
    try:return digest(derive(directory))==digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError):return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args()
    output=a.directory/'certificate.json'
    if output.exists():raise FileExistsError(output)
    proof=derive(a.directory);assert verify(a.directory,proof);rejected=[]
    mutations=[('false_global_claim',lambda q:q.__setitem__('global_recovery_proved',True)),
        ('false_label_count',lambda q:q.__setitem__('excluded_label_count',q['excluded_label_count']+1)),
        ('missing_live_replay',lambda q:q.__setitem__('complete_trees_freshly_replayed',False)),
        ('false_helper_scope',lambda q:q.__setitem__('helper_enclosures_inherited_only_from_verified_parent',False))]
    if proof['excluded_labels']:
        mutations.extend((('wrong_label',lambda q:q['excluded_labels'][0].__setitem__('phase',q['excluded_labels'][0]['phase']^1)),
                          ('missing_closed_tree',lambda q:q['trees'].pop())))
    for name,mutate in mutations:
        q=deepcopy(proof);mutate(q);assert not verify(a.directory,q);rejected.append(name)
    if proof['excluded_labels']:
        cid=proof['excluded_labels'][0]['id'];events,_=load_prefix(a.directory/f'cell_{cid}.cover.jsonl')
        nonroot=next((i for i,e in enumerate(events) if e['parent']!=0),None)
        if nonroot is not None:
            bad=deepcopy(events);bad[nonroot]['parent']=0
            try:validate_parents(bad,cid)
            except ValueError:rejected.append('child_relabelled_as_fresh_root')
            else:raise AssertionError('False parent inheritance accepted')
            bad=deepcopy(events);bad[nonroot]['parent']=bad[nonroot]['id']
            try:validate_parents(bad,cid)
            except ValueError:rejected.append('cyclic_helper_inheritance')
            else:raise AssertionError('Cyclic parent inheritance accepted')
    output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    assert verify(a.directory,decode(json.loads(output.read_text())))
    controls=dict(status='PASS',certificate_sha256=sha(output),source_sha256=sha(__file__),negative_controls=rejected,global_recovery_proved=False)
    (a.directory/'certificate_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],excluded_label_count=proof['excluded_label_count'],visited=sum(t['visited'] for t in proof['trees']),certificate_sha256=sha(output))),flush=True)


if __name__=='__main__':main()
