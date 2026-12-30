"""Exact group membership, closed native coverage, and live union/HC4 replay.

Every compatible original point has a retained signed label. Its proved
necessary native box is a member of exactly one selected coarse group.
Intersecting a branch with the hull of its intersections with all members
preserves that point; inherited helper intervals preserve it by induction.
Only completely empty group trees remove member labels in this consumer.
"""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import sys,json,argparse,subprocess,tempfile,os
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex'),str(HERE)]
import risley_lattice.validated_arithmetic
import current_native_group_selection as selection
import shared_power_native_graph as optical
import export_shared_power_binding as power_binding
import make_shared_power_lp_source as generator
from verify_cover import graph_contract,audit_events,load_prefix,sha
from verify_chain import check_binary,local
from verify_retained_native_branches import validate_parents
from check_sampled_sign_cones import encode,decode
from linear_dual import digest
GRAPH=BASE/'ibex/shared_power_native/graph_200.tsv'
GRAPH_SHA='7a1f4ebb96382eac7c7b7968263b54837e0c7c0fbbf6ea4faee9bbdbc07c38d2'
BINARY='cee751f23a3c8e6c49f5f60dc8b14bcd2c89a0de7c361ebc20afdc7b970ffc77'
_CACHE={}


def live_union_tree(graph,union,events,strategy,slices):
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime';manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    text='RISLEY_IBEX_TREE_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['parent'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for pair in e['input'] for v in pair)+'\n' for e in events)
    def linux(path):
        s=Path(path).resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
    with tempfile.TemporaryDirectory(prefix='native_union_replay_',dir=BASE/'ibex') as directory:
        request=Path(directory)/'tree.tsv';request.write_text(text,encoding='utf8',newline='\n')
        command=[linux(BASE/'ibex/binaries'/BINARY),linux(graph),'tree_replay','1','150',str(len(events)),'',linux(request),strategy,slices,'volume','physics',linux(union),linux(BASE/'ibex/shared_power_native/power_bindings.tsv')]
        if os.name=='nt':command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command];env=None
        else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
        process=subprocess.run(command,env=env,capture_output=True,text=True,timeout=180)
        if process.returncode:raise ValueError('Fresh native union/tree replay failed: '+process.stderr[-1000:])
        fresh=json.loads(process.stdout)
    expected=[]
    for event in events:
        row={k:event[k] for k in ('id','parent','empty')}
        if not event['empty']:row['contracted']=event['contracted']
        expected.append(row)
    if fresh['mode']!='tree_replay' or fresh['events']!=expected:raise ValueError('Inherited union/HC4 replay differs')
    return digest(expected)


def current(directory):
    directory=Path(directory).resolve();selected=decode(json.loads((directory/'selection.json').read_text()))
    if not selection.verify(selected):raise ValueError('Native group/member scope does not reconstruct')
    summary=json.loads((directory/'run_summary.json').read_text());runner=BASE/'ibex/run_native_groups_power_lp.py'
    if summary['selection_sha256']!=sha(directory/'selection.json') or summary['source_sha256']!=sha(runner) or summary['graph_sha256']!=GRAPH_SHA or summary['processed']!=len(summary['reports']):raise ValueError('Group producer binding changed')
    source=BASE/'ibex/shared_power_lp_cover.cpp'
    if source.read_text()!=generator.make():raise ValueError('Union/HC4 implementation changed')
    old=generator.previous.previous.SOURCE.read_text();new=source.read_text();start='  Interval image(';end='  std::vector<Interval> evaluate('
    if old[old.index(start):old.index(end)]!=new[new.index(start):new.index(end)]:raise ValueError('Archived interval primitive semantics changed')
    binary=BASE/'ibex/binaries'/BINARY;runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime'
    binding_path=BASE/'ibex/shared_power_native/power_bindings.tsv'
    if binding_path.read_text()!=power_binding.render(GRAPH):raise ValueError('Power projection helper binding differs from exact optical identities')
    paths=[binding_path,Path(power_binding.__file__),Path(generator.previous.previous.__file__),Path(__file__),Path(selection.__file__),Path(optical.__file__),Path(generator.__file__),Path(generator.previous.__file__),generator.previous.previous.SOURCE,
        HERE/'verify_cover.py',HERE/'verify_chain.py',HERE/'verify_retained_native_branches.py',source,runner,BASE/'ibex/build_shared_power_lp.py',
        binary,binary.with_suffix('.cpp'),binary.with_suffix('.json'),runtime/'dependency_manifest.json',runtime/'unpacked/opt/libibex/2.7.4/lib/libibex.so',
        GRAPH,GRAPH.with_suffix('.json'),directory/'selection.json',directory/'run_summary.json']
    bindings=dict(selected['input_and_source_hashes']);groups={g['id']:g for g in selected['groups']};seen=set();completed=[]
    if sha(GRAPH)!=GRAPH_SHA:raise ValueError('Changed full-observation graph')
    bindings.update(json.loads(GRAPH.with_suffix('.json').read_text())['source_hashes'])
    for row in summary['reports']:
        gid=row['id']
        if gid not in groups or gid in seen:raise ValueError('Repeated or unknown coarse group')
        seen.add(gid);group=groups[gid];run_path=directory/f'group_{gid}.json';run=json.loads(run_path.read_text());result=run['result'];paths.append(run_path)
        if row['members']!=group['member_count'] or row['complete']!=bool(result and result['complete_cover']):raise ValueError('Changed group summary')
        if row['complete'] and result['accuracy_covered']==0:
            completed.append((group,run));paths.extend((directory/f'group_{gid}.tsv',directory/f'group_{gid}.union.tsv',directory/f'group_{gid}.cover.jsonl'))
    bindings.update({str(p.relative_to(ROOT)):sha(p) for p in paths});selection.current.completed.check(bindings)
    return digest(bindings),selected,completed,bindings


def derive(directory):
    directory=Path(directory).resolve();initial,selected,completed,bindings=current(directory)
    if initial in _CACHE:return deepcopy(_CACHE[initial])
    if not optical.verify(GRAPH):raise ValueError('Canonical native graph failed')
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';prior,target,graph_binding=graph_contract(GRAPH,record,record.with_name('candidate.json'))
    excluded=[];trees=[];seen=set()
    for group,run in completed:
        gid=group['id'];request=directory/f'group_{gid}.tsv';union=directory/f'group_{gid}.union.tsv'
        if request.read_text()!=selection.root_text(group) or union.read_text()!=selection.union_text(group):raise ValueError('Executed group root/union differs from proved member bounds')
        strategy,slices=check_binary(run)
        if (run['status']!='completed' or run['result']['mode']!='cover' or run['result'].get('native_union_retained') is not True or
            run['binary_sha256']!=BINARY or run['graph_sha256']!=GRAPH_SHA or sha(local(run['command'][1]))!=GRAPH_SHA or
            local(run['command'][13]).read_text()!=power_binding.render(GRAPH) or
            run['resume_sha256']!=sha(request) or local(run['command'][7]).read_text()!=request.read_text() or
            run['union_sha256']!=sha(union) or local(run['command'][12]).read_text()!=union.read_text() or run['selection_sha256']!=sha(directory/'selection.json')):raise ValueError('Changed executed group scope')
        events,ignored=load_prefix(directory/f'group_{gid}.cover.jsonl')
        if ignored:raise ValueError('Truncated complete group tree')
        root=tuple(tuple(map(F,pair)) for pair in group['box']);state=audit_events(prior,target,events,run['result'],{gid:root},1000);validate_parents(events,gid)
        if state['pending'] or state['covered'] or not run['result']['complete_cover']:raise ValueError('Whole coarse group remains unresolved')
        arithmetic=live_union_tree(GRAPH,union,events,strategy,slices)
        for member in group['members']:
            label=(member['native_key'],member['phase'])
            if label in seen:raise ValueError('Overlapping group labels counted twice')
            seen.add(label);excluded.append(dict(id=len(excluded)+1,native_key=label[0],phase=label[1],coarse_root=group['coarse_root']))
        trees.append(dict(id=gid,coarse_root=group['coarse_root'],members=group['member_count'],visited=len(events),splits=state['splits'],empty_leaves=len(state['excluded']),arithmetic_binding=arithmetic))
    if current(directory)[0]!=initial:raise ValueError('Group dependency changed during replay')
    proof=dict(schema='replayed_native_union_group_trees.shared_power_lp.v1',status='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION',
        excluded_labels=excluded,excluded_label_count=len(excluded),completed_group_count=len(trees),trees=trees,
        exact_group_membership_and_closed_native_cover_reconstructed=True,complete_inherited_helper_and_union_replay=True,
        five_common_physical_power_variables_retained=True,lp_status_never_used_as_proof=True,
        every_lp_support_recomputed_with_outward_interval_arithmetic=True,
        original_unknown_parameters=18,original_full_native_label_scope_preserved=True,all_other_labels_retained=True,
        group_hull_gaps_removed_only_by_explicit_proved_necessary_union=True,graph_binding=graph_binding,
        input_and_source_hashes=bindings,dependency_binding=initial,selection_sha256=sha(directory/'selection.json'),global_recovery_proved=False)
    _CACHE[initial]=deepcopy(proof);return deepcopy(proof)


def verify(directory,proof):
    try:return digest(derive(directory))==digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError):return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args();output=a.directory/'certificate.json'
    if output.exists():raise FileExistsError(output)
    proof=derive(a.directory);assert verify(a.directory,proof);rejected=[]
    for name,change in (
        ('false_global_claim',lambda q:q.__setitem__('global_recovery_proved',True)),
        ('wrong_group_count',lambda q:q.__setitem__('completed_group_count',q['completed_group_count']+1)),
        ('missing_union_scope',lambda q:q.__setitem__('group_hull_gaps_removed_only_by_explicit_proved_necessary_union',False)),
        ('missing_fresh_replay',lambda q:q.__setitem__('complete_inherited_helper_and_union_replay',False))):
        q=deepcopy(proof);change(q);assert not verify(a.directory,q);rejected.append(name)
    output.write_text(json.dumps(proof,default=encode,indent=2)+'\n');assert verify(a.directory,decode(json.loads(output.read_text())))
    (a.directory/'certificate_controls.json').write_text(json.dumps(dict(status='PASS',certificate_sha256=sha(output),source_sha256=sha(__file__),negative_controls=rejected,global_recovery_proved=False),indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],completed_groups=proof['completed_group_count'],excluded_labels=proof['excluded_label_count'],certificate_sha256=sha(output))),flush=True)


if __name__=='__main__':main()
