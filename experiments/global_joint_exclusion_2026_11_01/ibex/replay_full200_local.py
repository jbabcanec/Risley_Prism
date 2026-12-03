"""Reproduce all eight full-record local contractions without scope promotion."""
from pathlib import Path
import json,sys,argparse
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'cover'))
from verify_chain import check_binary,check_replay
from verify_cover import load_prefix,sha
import normalized_temporal_native_graph as native
D=HERE/'normalized_temporal/full200_local8';G=HERE/'normalized_temporal/graph_200.tsv'
def main(prepare):
    events,ignored=load_prefix(D/'sweep.cover.jsonl')
    if ignored or len(events)!=8:raise ValueError('Incomplete full-record control')
    text='RISLEY_IBEX_REPLAY_V1 8\n'+''.join(str(e['id'])+' '+str(e['rounds'])+' '+' '.join(float(v).hex() for p in e['input'] for v in p)+'\n' for e in events)
    path=D/'replay_inputs.tsv'
    if prepare:
        if path.exists() and path.read_text()!=text:raise ValueError('Changed replay input')
        path.write_text(text,encoding='utf8',newline='\n');return
    if path.read_text()!=text or not native.verify(G):raise ValueError('Full-record graph or replay input changed')
    run=json.loads((D/'sweep.json').read_text());replay=json.loads((D/'replay.json').read_text());strategy,slices=check_binary(run)
    check_replay(events,replay,run,G,strategy,slices,text.encode())
    changed={}
    for e in events:
        if not e['empty']:
            for j,(a,b) in enumerate(zip(e['input'],e['contracted'])):
                if a!=b:changed[j]=changed.get(j,0)+1
    result=dict(status='EIGHT_FULL_RECORD_CONTRACTIONS_REPRODUCED',graph_canonical_rederived=True,all8_contractions_same_archived_binary_replayed=True,
        changed_native_coordinate_counts=changed,source_sha256=sha(Path(__file__)),graph_sha256=sha(G),run_sha256=sha(D/'sweep.json'),replay_sha256=sha(D/'replay.json'),
        original_selected_frontier_certificate_sha256=sha(HERE/'normalized_temporal/tree_quarter3/certificate_v2.json'),
        source_scope='Local test evidence only; no new global cover checkpoint exported',all_other_frontier_cells_retained=True,global_recovery_proved=False)
    (D/'replay_controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');main(ap.parse_args().prepare)
