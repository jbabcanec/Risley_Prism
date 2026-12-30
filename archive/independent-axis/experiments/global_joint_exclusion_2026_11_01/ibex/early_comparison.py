"""Compare temporal sample layouts on identical retained frontier cells."""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json,math,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cover'))
from verify_cover import box
from export_graph import export

def prepare():
    run=json.loads((HERE/'volume_cover_60s.json').read_text())
    cells=run['result']['frontier'];prior=json.loads((HERE.parent/'cover/spectral_seed.json').read_text())['native_prior_hex']
    widths=[F(float.fromhex(hi))-F(float.fromhex(lo)) for lo,hi in prior]
    def volume(cell):
        return math.prod((F(hi)-F(lo))/w for (lo,hi),w in zip(cell['box'],widths))
    # Largest64 plus192 evenly distributed IDs: deterministic diagnostic set.
    ranked=sorted(cells,key=lambda c:(-volume(c),c['id']))
    selected={c['id']:c for c in ranked[:64]}
    ordered=sorted(cells,key=lambda c:c['id'])
    for j in range(192):
        cell=ordered[j*(len(ordered)-1)//191];selected[cell['id']]=cell
    rows=['RISLEY_IBEX_REPLAY_V1 '+str(len(selected))]
    for cell in selected.values():
        rows.append(' '.join([str(cell['id']),'1',*[float(v).hex() for pair in cell['box'] for v in pair]]))
    request=HERE/'early_probe.tsv'
    if request.exists():raise FileExistsError(request)
    request.write_text('\n'.join(rows)+'\n',newline='\n')
    layouts={'early6':tuple(range(6)),'early12':tuple(range(12)),
             'spaced12':tuple(range(0,24,2))}
    for name,indices in layouts.items():export(indices,HERE/('graph_'+name+'.tsv'),joint_cuts=True)
    report=dict(source_run_sha256=hashlib.sha256((HERE/'volume_cover_60s.json').read_bytes()).hexdigest(),
        cells=list(selected.values()),sampled_native_volume=str(sum(map(volume,selected.values()),F(0))),
        layouts=layouts,all_other_cells_retained=True,global_recovery_proved=False)
    (HERE/'early_probe_selection.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(selected_cells=len(selected),sampled_volume=float(F(report['sampled_native_volume'])))))

def analyze():
    selected=json.loads((HERE/'early_probe_selection.json').read_text())
    inputs={c['id']:box(c['box']) for c in selected['cells']}
    rows=[]
    for name in ('sparse12','early6','early12','spaced12'):
        report=json.loads((HERE/('early_probe_'+name+'.json')).read_text())
        assert report['status']=='completed';out=report['result']['events'];assert len(out)==len(inputs)
        remaining=F(0);changed=0;excluded=0;bounds=0
        for event in out:
            original=inputs[event['id']]
            if event['empty']:excluded+=1;continue
            b=box(event['contracted']);assert all(a<=lo<=hi<=c for (a,c),(lo,hi) in zip(original,b))
            changed+=b!=original
            bounds+=sum(pair!=old for pair,old in zip(b,original))
            remaining+=math.prod((hi-lo)/(c-a) for (a,c),(lo,hi) in zip(original,b))
        rows.append(dict(layout=name,seconds=report['result']['seconds'],excluded=excluded,
                         changed=changed,changed_coordinates=bounds,
                         sum_per_cell_remaining_fraction=float(remaining)))
    result=dict(status='diagnostic_only',cells=len(inputs),layouts=rows,global_recovery_proved=False)
    (HERE/'early_probe_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','analyze'));a=p.parse_args()
    (prepare if a.mode=='prepare' else analyze)()
