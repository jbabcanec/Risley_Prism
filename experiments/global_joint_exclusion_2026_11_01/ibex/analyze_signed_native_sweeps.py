"""Exact matched batch accounting; contractor exclusions need live replay."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,sys,math,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(HERE.parent/'cover'),str(HERE.parent/'spectral')]
from check_sampled_sign_cones import decode
from verify_cover import graph_contract,audit_events,load_prefix,sha,box
from verify_chain import check_binary,local
D=HERE/'signed_native512'
def volume(b):return math.prod((F(y)-F(x) for x,y in b),start=F(1))
def analyze(name,graph,count,selected):
    run_path=D/(name+'.json');run=json.loads(run_path.read_text());check_binary(run)
    request=D/('requests512.tsv' if count==512 else 'requests64.tsv')
    if run['graph_sha256']!=sha(graph) or sha(local(run['command'][1]))!=sha(graph) or run['resume_sha256']!=sha(request):raise ValueError('Changed executed input')
    discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery';prior,target,_=graph_contract(graph,discovery/'record.json',discovery/'candidate.json')
    cells={c['id']:c for c in selected['cells'][:count]};pending={i:box([list(p) for p in c['box']]) for i,c in cells.items()}
    events,ignored=load_prefix(run_path.with_suffix('.cover.jsonl'))
    if ignored:raise ValueError('Truncated batch log')
    state=audit_events(prior,target,events,run['result'],pending,513)
    requests='RISLEY_IBEX_REPLAY_V1 '+str(len(events))+'\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    (D/(name+'_replay_inputs.tsv')).write_text(requests,encoding='utf8',newline='\n')
    empty=[dict(id=i,native_key=cells[i]['native_key'],phase=cells[i]['phase']) for i in state['excluded']]
    before=sum(map(volume,pending.values()),F(0));after=sum(map(volume,state['pending'].values()),F(0))
    changed=Counter(j for e in events if not e['empty'] for j,(a,b) in enumerate(zip(e['input'],e['contracted'])) if a!=b)
    report=dict(requested=count,processed=len(events),excluded=len(empty),unresolved=len(state['pending']),seconds=run['result']['seconds'],
        retained_selected_volume_ratio=None if not before else str(after/before),retained_selected_volume_ratio_float=None if not before else float(after/before),
        changed_native_coordinate_counts=dict(changed),excluded_labels=empty,graph_sha256=sha(graph),run_sha256=sha(run_path),log_sha256=sha(run_path.with_suffix('.cover.jsonl')))
    return report,{e['id']:e for e in events}
def main():
    selected=decode(json.loads((D/'selection.json').read_text()));reports={};events={}
    for name,graph,count in (('sparse512',HERE/'normalized_temporal/graph_12_matched.tsv',512),('full200_64',HERE/'normalized_temporal/graph_200.tsv',64)):
        reports[name],events[name]=analyze(name,graph,count,selected)
    baseline=F(0);full=F(0);initial=F(0);extra=[]
    for i,b in events['full200_64'].items():
        a=events['sparse512'][i]
        if a['input']!=b['input']:raise ValueError('Unmatched original native requests')
        initial+=volume(a['input'])
        if not a['empty']:baseline+=volume(a['contracted'])
        if not b['empty']:full+=volume(b['contracted'])
        if not a['empty'] and b['empty']:extra.append(i)
    result=dict(status='STRUCTURALLY_VALID_MATCHED_NATIVE_BATCH',selection_sha256=sha(D/'selection.json'),source_sha256=sha(Path(__file__)),
        batches=reports,matched_full_record_cells=len(events['full200_64']),matched_sparse_retention=float(baseline/initial),matched_full_retention=float(full/initial),
        additional_full_record_empty_ids=extra,all_unselected_and_unprocessed_labels_retained=True,
        new_contractor_exclusions_require_live_replay=True,global_recovery_proved=False)
    (D/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('matched_full_record_cells','matched_sparse_retention','matched_full_retention','additional_full_record_empty_ids')}),flush=True)
    print(json.dumps({k:{x:v[x] for x in ('processed','excluded','unresolved','seconds','changed_native_coordinate_counts')} for k,v in reports.items()}),flush=True)
if __name__=='__main__':main()
