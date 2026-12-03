"""Exact partition audit for the native quarter3 tree after proved LP cuts.

This diagnostic reports geometry and the complete frontier. It explicitly
does not certify contractor arithmetic until a separate fresh replay.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,sys,os,math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path.insert(0,str(HERE.parent/'cover'));sys.path.insert(0,str(HERE.parent/'spectral'));sys.path.insert(0,str(HERE))
from verify_cover import graph_contract,audit_events,load_prefix,box,sha,hexbox
from verify_chain import check_binary,local
from check_sampled_sign_cones import decode,encode
import normalized_temporal_native_graph as graph_module

def volume(b):
    return math.prod((F(hi)-F(lo) for lo,hi in b),start=F(1))

def audit():
    directory=HERE/'normalized_temporal/tree_quarter3';graph=directory.parent/'graph_12_matched.tsv'
    scope=decode(json.loads((directory/'scope.json').read_text()))
    for name,digest in scope['bindings'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed scope dependency: '+name)
    if not graph_module.verify(graph):raise ValueError('Canonical temporal graph changed')
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    prior,target,binding=graph_contract(graph,discovery/'record.json',discovery/'candidate.json')
    seed=tuple(tuple(F(v) for v in p) for p in scope['retained_seed'])
    expected='RISLEY_IBEX_FRONTIER_V1 2 1\n1 '+' '.join(float(v).hex() for p in seed for v in p)+'\n'
    if (directory/'seed.tsv').read_text()!=expected or sha(directory/'seed.tsv')!=scope['seed_sha256']:raise ValueError('Changed tree seed')
    run=json.loads((directory/'cover55.json').read_text());strategy,slices=check_binary(run)
    if run['status']!='completed' or run['result']['mode']!='cover':raise ValueError('Incomplete process')
    if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph):raise ValueError('Executed graph changed')
    if run['resume_sha256']!=sha(directory/'seed.tsv') or local(run['command'][7]).read_text()!=expected:raise ValueError('Executed seed changed')
    events,ignored=load_prefix(directory/'cover55.cover.jsonl')
    if ignored:raise ValueError('Truncated tree')
    state=audit_events(prior,target,events,run['result'],{1:seed},2)
    pending=state['pending'];v=sum(map(volume,pending.values()),F(0));original=scope['original_full_native_cell']
    splits=Counter(e['dimension'] for e in events if e['action']=='split')
    changes=Counter(j for e in events if not e['empty'] for j,(a,b) in enumerate(zip(e['input'],e['contracted'])) if a!=b)
    hull=[[min(b[j][0] for b in pending.values()),max(b[j][1] for b in pending.values())] for j in range(18)] if pending else []
    weighted=[sum((volume(b)*(b[j][1]-b[j][0])/(seed[j][1]-seed[j][0]) for b in pending.values()),F(0))/v for j in range(18)] if v else []
    requests='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(x).hex() for p in e['input'] for x in p)+'\n' for e in events)
    (directory/'replay_inputs.tsv').write_text(requests,encoding='utf8',newline='\n')
    checkpoint='RISLEY_IBEX_FRONTIER_V1 '+str(state['next_id'])+' '+str(len(pending))+'\n'+''.join(str(i)+' '+' '.join(float(x).hex() for p in b for x in p)+'\n' for i,b in sorted(pending.items()))
    (directory/'frontier.tsv').write_text(checkpoint,encoding='utf8',newline='\n')
    result=dict(schema='risley.temporal_quarter3_structural_diagnostic.v1',status='STRUCTURAL_PARTITION_VALID',
        complete_tree_exclusion=not pending and not state['covered'],nodes=len(events),splits=state['splits'],excluded_leaves=len(state['excluded']),frontier_count=len(pending),
        exact_remaining_seed_volume_fraction=v/volume(seed),exact_remaining_original_cell_volume_fraction=v/volume(original),
        remaining_seed_volume_fraction=float(v/volume(seed)),remaining_original_cell_volume_fraction=float(v/volume(original)),
        split_counts=dict(splits),contracted_coordinate_counts=dict(changes),frontier_native_hull=hull,
        volume_weighted_native_width_ratio_to_seed=list(map(float,weighted)),
        source_sha256=sha(Path(__file__)),scope_sha256=sha(directory/'scope.json'),graph_sha256=sha(graph),
        cover_sha256=sha(directory/'cover55.json'),log_sha256=sha(directory/'cover55.cover.jsonl'),
        replay_request_sha256=sha(directory/'replay_inputs.tsv'),frontier_sha256=sha(directory/'frontier.tsv'),
        all_unfinished_cells_retained=True,all18_original_native_scope_in_manifest=True,
        contractor_arithmetic_replayed=False,actual_exclusion_proof=False,global_recovery_proved=False)
    (directory/'structural.json').write_text(json.dumps(result,default=encode,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('nodes','excluded_leaves','frontier_count','complete_tree_exclusion','remaining_seed_volume_fraction','split_counts','contractor_arithmetic_replayed')}),flush=True)

if __name__=='__main__':audit()
