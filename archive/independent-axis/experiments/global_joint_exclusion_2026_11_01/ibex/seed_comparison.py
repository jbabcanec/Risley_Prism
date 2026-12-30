"""Compare contractors on every cell of the exact Fourier complement."""
from pathlib import Path
from fractions import Fraction as F
import argparse,hashlib,json
HERE=Path(__file__).resolve().parent;SEED=HERE.parent/'cover/spectral_seed.frontier.tsv'
def volume(box):
    v=F(1)
    for lo,hi in box:v*=F(hi)-F(lo)
    return v
def prepare():
    rows=SEED.read_text().splitlines();header=rows[0].split()
    assert header[0]=='RISLEY_IBEX_FRONTIER_V1' and len(rows)-1==int(header[2])
    output=['RISLEY_IBEX_REPLAY_V1 '+header[2]]
    for row in rows[1:]:
        words=row.split();assert len(words)==37
        output.append(words[0]+' 1 '+' '.join(words[1:]))
    path=HERE/'seed_replay.tsv'
    if path.exists():raise FileExistsError(path)
    path.write_text('\n'.join(output)+'\n',newline='\n')
    print(json.dumps(dict(cells=len(output)-1,source_sha256=hashlib.sha256(SEED.read_bytes()).hexdigest())))
def compare(samples):
    graph=HERE/'graph_12_joint.tsv'
    prior=[[float.fromhex(v) for v in line.split()[2:4]] for line in graph.read_text().splitlines()[2:20]]
    inputs={int(words[0]):[[float.fromhex(words[2+2*j]),float.fromhex(words[3+2*j])] for j in range(18)] for words in
        (line.split() for line in (HERE/'seed_replay.tsv').read_text().splitlines()[1:])}
    start_volume=sum(volume(box) for box in inputs.values());full_volume=volume(prior);methods={}
    for strategy in ('hc4','3bcid_stateless','acid_stateless'):
        path=HERE/f'seed_{samples}_{strategy}.json'
        if not path.exists():continue
        run=json.loads(path.read_text());result=run.get('result')
        if run['status']!='completed':methods[strategy]=dict(status=run['status']);continue
        out={e['id']:e for e in result['events']};assert set(out)==set(inputs)
        final_volume=F(0);changed=excluded=0
        for i,b in inputs.items():
            cell=out[i]
            if cell['empty']:excluded+=1;changed+=1;continue
            for (lo,hi),(a,z) in zip(cell['contracted'],b):assert a<=lo<=hi<=z
            changed+=cell['contracted']!=b;final_volume+=volume(cell['contracted'])
        methods[strategy]=dict(status='completed',seconds=result['seconds'],excluded_cells=excluded,changed_cells=changed,
            additional_original_prior_volume_removed=float((start_volume-final_volume)/full_volume),
            additional_volume_fraction_exact=str((start_volume-final_volume)/full_volume),
            remaining_original_prior_volume_fraction=float(final_volume/full_volume),
            run_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),binary_sha256=run['binary_sha256'])
    report=dict(seed_sha256=hashlib.sha256(SEED.read_bytes()).hexdigest(),input_cells=len(inputs),samples=samples,
        all_original_18_parameters_unknown=True,source_seed_is_complete_original_prior_complement=True,
        initial_complement_volume_fraction=float(start_volume/full_volume),methods=methods,truth_read=False,
        candidate_box_used=False,global_recovery_proved=False)
    path=HERE/f'seed_comparison_{samples}.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(report,indent=2)+'\n')
    for v in methods.values():v.pop('additional_volume_fraction_exact',None)
    print(json.dumps(report))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','compare'));parser.add_argument('--samples',type=int,default=12)
    a=parser.parse_args();prepare() if a.mode=='prepare' else compare(a.samples)
