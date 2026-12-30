"""Promote only complete native-label trees after fresh interval execution.

Unprocessed and unfinished roots are retained in their entirety. Each root
is reconstructed from the original priors and completed necessary cuts.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,argparse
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


def current(directory):
    directory=Path(directory).resolve();selected=decode(json.loads((directory/'selection.json').read_text()))
    if not selection.verify(selected):raise ValueError('Native root selection does not reconstruct')
    summary=json.loads((directory/'run_summary.json').read_text())
    if summary['selection_sha256']!=sha(directory/'selection.json') or summary['graph_sha256']!=GRAPH_SHA:raise ValueError('Wrong native batch inputs')
    runners=[BASE/'ibex/run_current_native_branches.py',BASE/'ibex/run_current_native_branches_v2.py']
    if summary['source_sha256'] not in [sha(p) for p in runners]:raise ValueError('Changed batch source')
    if summary['processed']!=len(summary['reports']) or summary['processed']>selected['count']:raise ValueError('Invalid processed prefix')
    bindings=dict(selected['input_and_source_hashes'])
    paths=[Path(__file__),GRAPH,GRAPH.with_suffix('.json'),HERE/'verify_cover.py',HERE/'verify_chain.py',HERE/'verify_signed_later_native_batch.py',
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
    binary=BASE/'ibex/binaries/7305befcb749473988a3d7557efec817bebaf24a42b9dda45b1dee03f6139b8f'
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
    excluded=[];events_by_strategy={};trees=[]
    for cell,run in completed:
        cid=cell['id'];request=directory/f'cell_{cid}.tsv'
        expected='RISLEY_IBEX_FRONTIER_V1 513 1\n'+str(cid)+' '+' '.join(float(v).hex() for p in cell['box'] for v in p)+'\n'
        strategy,slices=check_binary(run)
        if (run['status']!='completed' or run['result']['mode']!='cover' or run['graph_sha256']!=GRAPH_SHA or
            run['resume_sha256']!=sha(request) or request.read_text()!=expected or local(run['command'][7]).read_text()!=expected or
            sha(local(run['command'][1]))!=GRAPH_SHA or run['selection_sha256']!=sha(directory/'selection.json')):raise ValueError('Changed native tree scope')
        events,ignored=load_prefix(directory/f'cell_{cid}.cover.jsonl')
        if ignored:raise ValueError('Truncated complete native tree')
        root=tuple(tuple(F(v) for v in pair) for pair in cell['box'])
        state=audit_events(prior,target,events,run['result'],{cid:root},513)
        if state['pending'] or state['covered'] or not run['result']['complete_cover']:raise ValueError('Label is not wholly excluded')
        events_by_strategy.setdefault((strategy,slices),[]).extend(events)
        excluded.append(dict(id=cid,native_key=cell['native_key'],phase=cell['phase']))
        trees.append(dict(id=cid,visited=len(events),splits=state['splits'],empty_terminal_leaves=len(state['excluded']),pending=0))
    arithmetic=[]
    for (strategy,slices),events in events_by_strategy.items():
        for begin in range(0,len(events),64):
            chunk=events[begin:begin+64]
            arithmetic.append(dict(strategy=strategy,slices=slices,count=len(chunk),binding=live_events(GRAPH,chunk,strategy,slices)))
    if current(directory)[0]!=initial:raise ValueError('Native proof dependency changed during replay')
    proof=dict(schema='freshly_replayed_complete_native_label_trees.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        excluded_labels=excluded,excluded_label_count=len(excluded),trees=trees,arithmetic_batches=arithmetic,
        original_unknown_parameters=18,original_full_native_label_scope_preserved=True,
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
        ('missing_live_replay',lambda q:q.__setitem__('complete_trees_freshly_replayed',False))]
    if proof['excluded_labels']:
        mutations.extend((('wrong_label',lambda q:q['excluded_labels'][0].__setitem__('phase',q['excluded_labels'][0]['phase']^1)),
                          ('missing_closed_tree',lambda q:q['trees'].pop())))
    for name,mutate in mutations:
        q=deepcopy(proof);mutate(q);assert not verify(a.directory,q);rejected.append(name)
    output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    assert verify(a.directory,decode(json.loads(output.read_text())))
    controls=dict(status='PASS',certificate_sha256=sha(output),source_sha256=sha(__file__),negative_controls=rejected,global_recovery_proved=False)
    (a.directory/'certificate_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],excluded_label_count=proof['excluded_label_count'],visited=sum(t['visited'] for t in proof['trees']),certificate_sha256=sha(output))),flush=True)


if __name__=='__main__':main()
