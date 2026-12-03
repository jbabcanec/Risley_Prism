"""Construct deterministic witnesses from false-positive archived fits."""
from lisa_failure_probe import *
from risley_lattice.ambiguity import certify_pair


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--count',type=int,default=12)
    args=parser.parse_args()
    rows=[r for r in load_rows(args.input) if r['trail'][-1].get('mse',1e30)<1e-12]
    rows=sorted(rows,key=identity_order)[:args.count]
    with args.output.open('x',encoding='utf-8') as out:
        for row in rows:
            rung=row['trail'][-1];T=rung['T'];n=int(T/DT)
            a=case_at(row['case'],row['seed0']);b=np.asarray(rung['x18'])
            y=vec2pat(a,n,T)
            # All observations: no favorable mask selection.
            pair=certify_pair(a,b,n_points=n,time_limit=T,pattern=y,
                eta=1e-5,tolerance=np.full(18,1e-3))
            result=dict(case=row['case'],classes=row['classes'],T=T,
                old_mse=rung['mse'],error=rung['err'],minus=a.tolist(),plus=b.tolist(),
                reference_eta=1e-5,reference_tolerance='1e-3 in each native coordinate, matching archived criterion',
                witness=pair)
            out.write(json.dumps(result,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))+'\n');out.flush()
            print(json.dumps({k:v for k,v in result.items() if k not in ('minus','plus','witness')} | 
                {k:v for k,v in pair.items() if k in ('ok','reason','common_observation_eta','actual_observation_eta','uniform_accuracy_impossible','actual_accuracy_impossible')}),flush=True)

if __name__=='__main__':main()
