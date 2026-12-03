"""Bounded deterministic replay/resume checks; observations only."""
from pathlib import Path
import argparse,hashlib,json
HERE=Path(__file__).resolve().parent
BASE=HERE/'cover_graph_12_joint_chunked_256.json'

def events(path):return [json.loads(line) for line in path.read_text().splitlines()]
def hexes(box):return ' '.join(float(v).hex() for pair in box for v in pair)
def prepare():
    run=json.loads(BASE.read_text());log=BASE.with_suffix('.cover.jsonl');rows=events(log)
    replay=['RISLEY_IBEX_REPLAY_V1 '+str(len(rows))]
    replay += [str(e['id'])+' '+str(e['rounds'])+' '+hexes(e['input']) for e in rows]
    frontier=run['result']['frontier']
    resume=[f"RISLEY_IBEX_FRONTIER_V1 {run['result']['next_id']} {len(frontier)}"]
    resume += [str(e['id'])+' '+hexes(e['box']) for e in frontier]
    for name,lines in (('control_replay.tsv',replay),('control_resume.tsv',resume)):
        path=HERE/name
        if path.exists():raise FileExistsError(path)
        path.write_text('\n'.join(lines)+'\n',newline='\n')
    print(json.dumps(dict(replay_events=len(rows),resume_frontier=len(frontier))))

def check():
    original=events(BASE.with_suffix('.cover.jsonl'))
    replay=json.loads((HERE/'control_replay_result.json').read_text())['result']['events']
    assert len(original)==len(replay)==256
    for before,after in zip(original,replay):
        assert before['id']==after['id'] and before['empty']==after['empty']
        if not before['empty']:assert before['contracted']==after['contracted']
    resumed=events(HERE/'control_resume_result.cover.jsonl')
    fresh=events(HERE/'control_fresh512_result.cover.jsonl')
    assert original+resumed==fresh
    a=json.loads((HERE/'control_resume_result.json').read_text())['result']
    b=json.loads((HERE/'control_fresh512_result.json').read_text())['result']
    assert a['frontier']==b['frontier'] and a['next_id']==b['next_id']
    report=dict(exact_arithmetic_replay_events=len(replay),resumed_events=len(resumed),
        combined_events_exactly_match_fresh_run=True,complete_frontier_exactly_matches=True,
        native_unknowns=18,truth_read=False,global_recovery_proved=False,
        trust_scope='Re-execution in the same archived IBEX runtime; not independent interval arithmetic',
        files={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (BASE,BASE.with_suffix('.cover.jsonl'),HERE/'control_replay_result.json',
             HERE/'control_resume_result.json',HERE/'control_fresh512_result.json')})
    path=HERE/'replay_resume_controls.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','check'))
    args=parser.parse_args();prepare() if args.mode=='prepare' else check()
