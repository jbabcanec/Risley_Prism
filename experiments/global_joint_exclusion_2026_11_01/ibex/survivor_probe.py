"""Fixed deterministic survivor comparison, without changing any proof frontier."""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,math
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def volume(b):return math.prod(float(hi)-float(lo) for lo,hi in b)
ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','analyze'));a=ap.parse_args()
if a.action=='prepare':
    source=HERE/'t0beam_sweep.json';cells=json.loads(source.read_text())['result']['frontier']
    largest=sorted(cells,key=lambda c:(-volume(c['box']),c['id']))[:256]
    taken={c['id'] for c in largest};rest=sorted((c for c in cells if c['id'] not in taken),key=lambda c:c['id'])
    selected=largest+[rest[j*(len(rest)-1)//255] for j in range(256)]
    assert len({c['id'] for c in selected})==512
    report=dict(source_sha256=sha(source),selection='256 largest geometric cells plus256 uniformly spaced remaining IDs',
        candidate_or_truth_used_for_selection=False,cells=selected,global_recovery_proved=False)
    path=HERE/'survivor_probe_selection.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n')
    for rounds in (1,3):
        rows=['RISLEY_IBEX_REPLAY_V1 512']+[' '.join([str(c['id']),str(rounds),*[float(v).hex() for p in c['box'] for v in p]]) for c in selected]
        (HERE/f'survivor_probe_{rounds}.tsv').write_text('\n'.join(rows)+'\n')
    print('Saved fixed512-cell selection and one/three-round requests.')
else:
    selection=HERE/'survivor_probe_selection.json';selected=json.loads(selection.read_text())['cells'];before=sum(volume(c['box']) for c in selected)
    summaries={}
    for name in ('beam_repeat','full_t0','temporal_hc4','temporal_3bcid','prefix_hc4','beam_temporal'):
        path=HERE/f'survivor_{name}.json';run=json.loads(path.read_text())
        if run['status']!='completed':summaries[name]=dict(status=run['status']);continue
        events=run['result']['events'];assert len(events)==512
        changed=[0]*18;excluded=0;after=0.
        for c,e in zip(selected,events):
            assert c['id']==e['id']
            if e['empty']:excluded+=1;continue
            assert all(F(lo)<=F(a)<=F(b)<=F(hi) for (lo,hi),(a,b) in zip(c['box'],e['contracted']))
            after+=volume(e['contracted'])
            for j in range(18):changed[j]+=c['box'][j]!=e['contracted'][j]
        summaries[name]=dict(status='completed',seconds=run['result']['seconds'],excluded_cells=excluded,
            geometric_remaining_ratio=after/before,changed_coordinate_cell_counts=changed,
            source_sha256=sha(path),binary_sha256=run['binary_sha256'],graph_sha256=run['graph_sha256'])
    report=dict(selection_sha256=sha(selection),cells=512,results=summaries,
        comparison_only_all_other_frontier_cells_retained=True,volume_is_probability=False,global_recovery_proved=False)
    path=HERE/'survivor_probe_summary.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
