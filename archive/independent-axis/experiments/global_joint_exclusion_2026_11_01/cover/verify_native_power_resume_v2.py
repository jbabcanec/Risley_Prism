"""Independent complete-prefix replay for resumable necessary native covers.

Every selected root must be an unchanged member of the preceding frontier.
Every unselected root remains byte-exact in the next frontier. Each stage
restarts from canonical helper bounds and replays its whole parent forest.
The certificate proves a retained partial cover, never global recovery.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,subprocess,tempfile,os,argparse
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'ibex'),str(HERE)]
import risley_lattice.validated_arithmetic
import verify_native_group_trees_power_lp as seed_check
import shared_power_subset_graph as subset
import make_shared_power_lp_resilient_source as generator
import export_shared_power_binding as binding
from verify_cover import audit_events,load_prefix,graph_contract,box,sha
from verify_chain import check_binary,local
from linear_dual import digest
from check_sampled_sign_cones import encode,decode
GRAPH=BASE/'ibex/shared_power_subset/graph.tsv'
POWER=BASE/'ibex/shared_power_subset/power_bindings.tsv'
BINARY='c46e3b6627b920d892c41ff97835829bb80aa51d29fa606628c854ef03775950'


def parents(events,roots):
    expected={i:0 for i in roots}
    for event in events:
        if event['id'] not in expected or event.get('parent')!=expected[event['id']]:raise ValueError('Wrong resumed parent forest')
        if event['action']=='split':
            for child in event['children']:
                if child in expected:raise ValueError('Repeated child in resumed forest')
                expected[child]=event['id']


def advance(prior,target,frontier,next_id,selected,events,result):
    if len(set(selected))!=len(selected) or any(type(i) is not int or i not in frontier for i in selected):raise ValueError('A selected root is absent or duplicated')
    roots={i:frontier[i] for i in selected};parents(events,roots)
    state=audit_events(prior,target,events,result,roots,next_id)
    following={i:b for i,b in frontier.items() if i not in roots}
    if any(i in following for i in state['pending']):raise ValueError('Child collides with an unselected root')
    following.update(state['pending'])
    return following,state


def request_text(roots,next_id):
    return 'RISLEY_IBEX_FRONTIER_V1 '+str(next_id)+' '+str(len(roots))+'\n'+''.join(str(i)+' '+' '.join(float(v).hex() for pair in b for v in pair)+'\n' for i,b in roots.items())


def live(events,union,strategy,slices):
    runtime=ROOT/'experiments/global_exclusion_continue_2026_11_01/runtime';manifest=json.loads((runtime/'dependency_manifest.json').read_text())
    def linux(path):
        s=Path(path).resolve().as_posix();return '/mnt/'+s[0].lower()+s[2:] if len(s)>1 and s[1]==':' else s
    text='RISLEY_IBEX_TREE_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['parent'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for pair in e['input'] for v in pair)+'\n' for e in events)
    with tempfile.TemporaryDirectory(prefix='power_resume_replay_',dir=BASE/'ibex') as tmp:
        request=Path(tmp)/'forest.tsv';request.write_text(text,encoding='utf8',newline='\n')
        command=[linux(BASE/'ibex/binaries'/BINARY),linux(GRAPH),'tree_replay','1','150',str(len(events)),'',linux(request),strategy,slices,'volume','physics',linux(union),linux(POWER)]
        if os.name=='nt':command=['wsl','--distribution','Ubuntu','--','env','LD_LIBRARY_PATH='+manifest['ld_library_path'],*command];env=None
        else:env=dict(os.environ,LD_LIBRARY_PATH=manifest['ld_library_path'])
        p=subprocess.run(command,env=env,capture_output=True,text=True,timeout=180)
        if p.returncode:raise ValueError('Resumed arithmetic replay failed: '+p.stderr[-1500:])
        actual=json.loads(p.stdout)
    expected=[]
    for event in events:
        row={k:event[k] for k in ('id','parent','empty')}
        if not event['empty']:row['contracted']=event['contracted']
        expected.append(row)
    if actual['events']!=expected:raise ValueError('Resumed interval/LP forest replay differs')
    return digest(expected)


def derive(directory):
    directory=Path(directory).resolve();checkpoint=json.loads((directory/'checkpoint.json').read_text())
    seed=local(checkpoint['seed_directory']);gid=checkpoint['seed_group']
    _,selected,_,dependencies=seed_check.current(seed)
    group=next(g for g in selected['groups'] if g['id']==gid);union=seed/f'group_{gid}.union.tsv'
    if union.read_text()!=seed_check.selection.union_text(group):raise ValueError('Original necessary native union changed')
    if not seed_check.optical.verify(seed_check.GRAPH) or not subset.verify(GRAPH):raise ValueError('Canonical native optical graph failed')
    if POWER.read_text()!=binding.render(GRAPH):raise ValueError('Subset common-power binding changed')
    source=BASE/'ibex/shared_power_lp_resilient_cover.cpp'
    if source.read_text()!=generator.make():raise ValueError('Subset interval/LP source changed')
    checked_source=(BASE/'ibex/shared_power_lp_cover.cpp').read_text();actual_source=source.read_text()
    start='  double support(';end='  bool contract('
    if checked_source[checked_source.index(start):checked_source.index(end)]!=actual_source[actual_source.index(start):actual_source.index(end)]:raise ValueError('Rationally checked interval dual support changed')
    if seed_check.GRAPH.read_text().splitlines()[:20]!=GRAPH.read_text().splitlines()[:20]:raise ValueError('Native priors or target changed across stages')
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    prior,target,contract=graph_contract(GRAPH,record,record.with_name('candidate.json'))
    seed_path=seed/f'group_{gid}.json';seed_report=json.loads(seed_path.read_text());strategy,slices=check_binary(seed_report)
    if checkpoint['seed_report_sha256']!=sha(seed_path):raise ValueError('Seed checkpoint changed')
    events,ignored=load_prefix(seed/f'group_{gid}.cover.jsonl')
    if ignored:raise ValueError('Truncated seed tree')
    root=tuple(tuple(map(F,pair)) for pair in group['box']);parents(events,{gid:root})
    state=audit_events(prior,target,events,seed_report['result'],{gid:root},1000)
    if (seed/f'group_{gid}.tsv').read_text()!=seed_check.selection.root_text(group):raise ValueError('Seed native request changed')
    arithmetic=seed_check.live_union_tree(seed_check.GRAPH,union,events,strategy,slices)
    frontier=state['pending'];next_id=state['next_id'];covered=len(state['covered']);total=len(events)
    stages=[dict(stage=0,events=len(events),arithmetic_binding=arithmetic,frontier_count=len(frontier))]
    paths=[Path(__file__),Path(subset.__file__),Path(generator.__file__),Path(binding.__file__),
        Path(generator.previous.__file__),Path(generator.previous.previous.__file__),
        BASE/'ibex/resume_native_power_cover_v2.py',source,GRAPH,GRAPH.with_suffix('.json'),POWER,
        seed_path,seed/f'group_{gid}.tsv',seed/f'group_{gid}.cover.jsonl',union,directory/'checkpoint.json']
    for ordinal,summary in enumerate(checkpoint['stages'],1):
        if summary['stage']!=ordinal:raise ValueError('Missing continuation stage')
        path=directory/f'stage_{ordinal:03}.json';run=json.loads(path.read_text());request=path.with_suffix('.tsv');log=path.with_suffix('.cover.jsonl')
        if summary['run_sha256']!=sha(path) or run['stage']!=ordinal or run['input_next_id']!=next_id:raise ValueError('Stage binding changed')
        strategy,slices=check_binary(run);command=run['command']
        if (run['binary_sha256']!=BINARY or run['graph_sha256']!=sha(GRAPH) or sha(local(command[1]))!=sha(GRAPH) or
            run['resume_sha256']!=sha(request) or local(command[7]).read_bytes()!=request.read_bytes() or
            run['union_sha256']!=sha(union) or local(command[12]).read_bytes()!=union.read_bytes() or
            run['power_binding_sha256']!=sha(POWER) or local(command[13]).read_bytes()!=POWER.read_bytes()):raise ValueError('Executed stage scope changed')
        chosen=run['selected_root_ids'];roots={i:frontier[i] for i in chosen}
        if request.read_text()!=request_text(roots,next_id):raise ValueError('Selected native roots changed')
        events,ignored=load_prefix(log)
        if ignored:raise ValueError('Truncated resumed forest')
        frontier,state=advance(prior,target,frontier,next_id,chosen,events,run['result'])
        arithmetic=live(events,union,strategy,slices);next_id=state['next_id'];covered+=len(state['covered']);total+=len(events)
        if summary['visited']!=len(events) or summary['frontier_count']!=len(frontier):raise ValueError('Changed continuation counters')
        stages.append(dict(stage=ordinal,events=len(events),empty_leaves=len(state['excluded']),arithmetic_binding=arithmetic,frontier_count=len(frontier)))
        paths.extend((path,request,log));print(json.dumps(dict(replayed_stage=ordinal,events=len(events),frontier_count=len(frontier))),flush=True)
    final={r['id']:box(r['box']) for r in checkpoint['frontier']}
    if len(final)!=len(checkpoint['frontier']) or final!=frontier or checkpoint['next_id']!=next_id or checkpoint['accuracy_covered_leaves']!=covered:raise ValueError('Final checkpoint dropped or changed necessary regions')
    for name,value in checkpoint['input_and_source_hashes'].items():
        if sha(local(name))!=value:raise ValueError('Changed continuation input '+name)
        paths.append(local(name))
    dependencies.update({str(p.relative_to(ROOT)):sha(p) for p in paths});seed_check.selection.current.completed.check(dependencies)
    return dict(schema='replayed_resumable_native_group_cover.v1',status='CERTIFIED_PARTIAL_NATIVE_COVER',original_group=gid,
        coarse_root=group['coarse_root'],original_member_labels=group['member_count'],remaining_native_boxes=len(frontier),
        stages=stages,total_replayed_events=total,accuracy_covered_leaves=covered,next_id=next_id,
        frontier=[dict(id=i,box=b) for i,b in sorted(frontier.items())],all_unselected_roots_retained=True,
        every_native_transition_and_lp_bound_freshly_replayed=True,helper_restart_only_widens=True,
        original18_parameters_unknown=True,all_other_global_groups_retained=True,subset_used_only_for_necessary_exclusion=True,
        graph_binding=contract,input_and_source_hashes=dependencies,global_recovery_proved=False)


def negative_controls():
    prior=tuple((F(-1),F(1)) for _ in range(18));target=tuple((F(-1,1000),F(1,1000)) for _ in range(18));roots={1:prior,2:prior}
    result=dict(frontier=[],visited=1,excluded=1,accuracy_covered=0,splits=0,frontier_count=0,complete_cover=True,next_id=3)
    event=dict(id=1,parent=0,input=[[float(a),float(b)] for a,b in prior],rounds=1,empty=True,action='excluded')
    following,_=advance(prior,target,roots,3,[1],[event],result)
    if following!={2:prior}:raise AssertionError('Unselected root was lost')
    bad=deepcopy(event);bad['parent']=2
    try:advance(prior,target,roots,3,[1],[bad],result)
    except ValueError:pass
    else:raise AssertionError('Wrong resumed parent accepted')
    try:advance(prior,target,roots,3,[1,1],[event],result)
    except ValueError:pass
    else:raise AssertionError('Duplicated root accepted')
    return dict(unselected_root_explicitly_retained=True,wrong_parent_rejected=True,duplicated_selected_root_rejected=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);a=p.parse_args();output=a.directory/'certificate.json'
    if output.exists():raise FileExistsError(output)
    controls=negative_controls();proof=derive(a.directory)
    output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    (a.directory/'certificate_controls.json').write_text(json.dumps(dict(status='PASS',certificate_sha256=sha(output),source_sha256=sha(Path(__file__)),controls=controls,global_recovery_proved=False),indent=2)+'\n')
    print(json.dumps(dict(status=proof['status'],remaining_native_boxes=proof['remaining_native_boxes'],replayed_events=proof['total_replayed_events'],certificate_sha256=sha(output))),flush=True)
