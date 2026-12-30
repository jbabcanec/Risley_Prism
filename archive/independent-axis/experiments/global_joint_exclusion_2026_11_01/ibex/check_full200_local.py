"""Small full-record vs sparse-record comparison on identical native cells."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,hashlib
HERE=Path(__file__).resolve().parent;D=HERE/'normalized_temporal/full200_local8'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def volume(b):return math.prod((F(y)-F(x) for x,y in b),start=F(1))
def prepare():
    source=HERE/'normalized_secant/matched_frontier.tsv';rows=source.read_text().splitlines()
    D.mkdir(exist_ok=True);(D/'requests.tsv').write_text('RISLEY_IBEX_FRONTIER_V1 '+rows[0].split()[1]+' 8\n'+'\n'.join(rows[1:9])+'\n',encoding='utf8',newline='\n')
    (D/'selection.json').write_text(json.dumps(dict(source_request_sha256=sha(source),source_proof=sha(HERE/'normalized_temporal/tree_quarter3/certificate_v2.json'),
        selected_rows=list(range(1,9)),selection_rule='first8 largest exact-volume pending branches; no candidate/true parameters',
        all_unselected_regions_retained=True,global_recovery_proved=False),indent=2)+'\n')
def summarize():
    old={e['id']:e for e in map(json.loads,(HERE/'normalized_secant/baseline256.cover.jsonl').read_text().splitlines())}
    new=list(map(json.loads,(D/'sweep.cover.jsonl').read_text().splitlines()));run=json.loads((D/'sweep.json').read_text())
    if len(new)!=8 or run['result']['visited']!=8:raise ValueError('Unprocessed local controls retained; comparison incomplete')
    original=sum((volume(e['input']) for e in new),F(0));before=after=F(0);extra=[];changed=[]
    for e in new:
        b=old[e['id']]
        if e['input']!=b['input']:raise ValueError('Different native requests')
        if not b['empty']:before+=volume(b['contracted'])
        if not e['empty']:after+=volume(e['contracted'])
        if e['empty'] and not b['empty']:extra.append(e['id'])
        if e['empty']!=b['empty'] or (not e['empty'] and e['contracted']!=b['contracted']):changed.append(e['id'])
    result=dict(status='MATCHED_FULL_RECORD_NATIVE_CONTROL',cells=8,baseline_retention=float(before/original),full200_retention=float(after/original),
        exact_baseline_retention=str(before/original),exact_full200_retention=str(after/original),additional_empty_cells=extra,changed_native_output_cells=changed,
        full200_seconds=run['result']['seconds'],source_sha256=sha(Path(__file__)),graph_sha256=run['graph_sha256'],
        additional_graph_rows_are_all_actual_observations=True,all_original_native_scope_preserved=True,
        new_contractions_not_independently_replayed=True,global_recovery_proved=False)
    (D/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');a=p.parse_args();prepare() if a.prepare else summarize()
