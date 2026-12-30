"""Adaptive refinement of completed frozen-replay failures; preserve originals."""
from lisa_failure_probe import *
from risley_lattice.precision import polish_extended
from risley_lattice.glass_search import polish_glass_grid
from risley_lattice.fmodel import forward_point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = ROOT/'experiments/results/lisa_2026_09_10/full_replay_v1/cases.jsonl'
    selected = {int(c) for c in args.cases.split(',')}
    records = [r for r in load_rows(source) if r['case'] in selected]
    assert {r['case'] for r in records} == selected
    manifest = dict(cases=sorted(selected),
        selection='Adaptive follow-up of completed frozen-policy failures',
        source_rows_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ['experiments/replay_refinement_followup.py', 'risley_lattice/precision.py',
             'risley_lattice/glass_search.py', 'risley_lattice/separable.py', 'risley_lattice/solve.py']})
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    with args.output.open('x',encoding='utf-8') as out:
        for original in records:
            case=original['case'];truth=case_at(case);y=vec2pat(truth,1600,80.)
            x=np.array(original['x18']);start=time.perf_counter();stages=[]
            for name,solver in [('extended-prefix',polish_extended),('glass-grid',polish_glass_grid)]:
                x,mse,info=solver(x,y)
                stages.append(dict(stage=name,mse=mse,info=info))
                if mse<1e-23:break
            _,_,physical=forward_point(x,1600,80.)
            error=float(np.max(abs(x-truth)))
            result=dict(case=case,x18=x.tolist(),error=error,recovered=error<.001,
                mse=float(np.mean((vec2pat(x,1600,80.)-y)**2)),
                seconds=time.perf_counter()-start,physical_margins=physical,
                original_error=original['error'],stages=stages)
            out.write(json.dumps(result)+'\n');out.flush()
            print(json.dumps({k:v for k,v in result.items() if k not in ('x18','stages')}),flush=True)


if __name__ == '__main__':main()
