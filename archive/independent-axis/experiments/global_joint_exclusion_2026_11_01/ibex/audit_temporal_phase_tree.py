"""Exact structural and scheduling audit for the balanced phase pilot."""
from audit_temporal_tree import *

def main():
    directory=HERE/'normalized_temporal/tree_quarter3_phase';graph=directory.parent/'graph_12_matched.tsv'
    scope=decode(json.loads((directory/'scope.json').read_text()));seed=tuple(tuple(F(v) for v in p) for p in scope['retained_seed'])
    base=directory.parent/'tree_quarter3'
    if (directory/'scope.json').read_bytes()!=(base/'scope.json').read_bytes() or (directory/'seed.tsv').read_bytes()!=(base/'seed.tsv').read_bytes():raise ValueError('Matched original scope/seed changed')
    for name,digest in scope['bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed original scope dependency')
    if not graph_module.verify(graph):raise ValueError('Canonical temporal graph failed')
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    prior,target,binding=graph_contract(graph,discovery/'record.json',discovery/'candidate.json')
    run=json.loads((directory/'cover55.json').read_text());strategy,slices=check_binary(run)
    if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph changed')
    if run['resume_sha256']!=sha(directory/'seed.tsv') or local(run['command'][7]).read_bytes()!=(directory/'seed.tsv').read_bytes():raise ValueError('Executed seed changed')
    if run['result']['split_rule']!='phase3' or run['command'][11]!='phase3':raise ValueError('Wrong schedule')
    events,ignored=load_prefix(directory/'cover55.cover.jsonl')
    if ignored:raise ValueError('Truncated balanced tree')
    state=audit_events(prior,target,events,run['result'],{1:seed},2);depths={1:0}
    for e in events:
        d=depths.pop(e['id'])
        if e.get('depth')!=d:raise ValueError('Logged depth differs from complete path')
        if e['action']=='split':
            if d%3==2 and e['dimension'] not in (6,7,8):raise ValueError('Expected scheduled phase subdivision')
            for child in e['children']:depths[child]=d+1
        elif e['action'] in ('frontier','unsplittable_frontier'):depths[e['id']]=d
    pending=state['pending']
    if set(depths)!=set(pending):raise ValueError('Depth map omits retained branches')
    v=sum(map(volume,pending.values()),F(0));old=decode(json.loads((base/'structural.json').read_text()))
    request='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(x).hex() for p in e['input'] for x in p)+'\n' for e in events)
    (directory/'replay_inputs.tsv').write_text(request,encoding='utf8',newline='\n')
    frontier='RISLEY_IBEX_FRONTIER_V1 '+str(state['next_id'])+' '+str(len(pending))+'\n'+''.join(str(i)+' '+' '.join(float(x).hex() for p in b for x in p)+'\n' for i,b in sorted(pending.items()))
    (directory/'frontier.tsv').write_text(frontier,encoding='utf8',newline='\n')
    result=dict(status='STRUCTURAL_PARTITION_AND_PHASE_SCHEDULE_VALID',nodes=len(events),splits=state['splits'],excluded_leaves=len(state['excluded']),frontier_count=len(pending),
        complete_original_cell_exclusion=not pending and not state['covered'],accuracy_covered_leaves=len(state['covered']),
        remaining_seed_volume_ratio=str(v/volume(seed)),remaining_seed_volume_ratio_float=float(v/volume(seed)),
        remaining_original_cell_outer_volume_ratio=str(v/volume(scope['original_full_native_cell'])),
        original_schedule_seed_volume_ratio_float=old['remaining_seed_volume_fraction'],
        split_counts=dict(Counter(e['dimension'] for e in events if e['action']=='split')),
        depth_counts=dict(Counter(depths.values())),binary_sha256=run['binary_sha256'],source_sha256=sha(Path(__file__)),
        graph_sha256=sha(graph),scope_sha256=sha(directory/'scope.json'),run_sha256=sha(directory/'cover55.json'),event_sha256=sha(directory/'cover55.cover.jsonl'),
        all_retained_frontier_preserved=True,scheduling_only_kernel_change=True,contractor_arithmetic_replayed=False,global_recovery_proved=False)
    (directory/'structural.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
