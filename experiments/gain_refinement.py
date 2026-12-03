"""Controlled exact reparameterization test on the 48 failed near fits."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.gains import polish_gains,GainResidual


def evaluate(row):
    t=case_at(row['case']);y=vec2pat(t,1600,80.);start=time.perf_counter()
    x,mse,info=polish_gains(np.array(row['x18']),y)
    error=float(np.max(abs(x-t)))
    return dict(case=row['case'],x18=x.tolist(),mse=mse,error=error,recovered=error<1e-3,info=info,
        seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    x=case_at(357166);y=vec2pat(x);x0=x.copy();x0[3:6]*=1.1
    r=GainResidual(x0,y,np.ones(200,bool));q=r.q0.copy()
    rng=np.random.default_rng(71);d=rng.normal(size=len(q))*r.scale;d/=np.linalg.norm(d)
    h=1e-6;J=r.jac(q);fd=(r.fun(q+h*d)-r.fun(q-h*d))/(2*h)
    rel=float(np.linalg.norm(fd-J@d)/np.linalg.norm(fd));assert rel<1e-5,rel
    print('GAIN JACOBIAN',rel,flush=True)
    source=ROOT/'experiments/results/lisa_2026_09_10/extended_archive_v1.jsonl'
    rows=[r for r in load_rows(source) if not r['recovered']]
    # Separate added development check of the weak exact-collision case.
    rows.append(next(r for r in load_rows(ROOT/'experiments/results/lisa_2026_09_10/relation_recovery_v1.jsonl') if r['case']==357166))
    args.output.with_suffix('.manifest.json').write_text(json.dumps(dict(cases=[r['case'] for r in rows],
        selection='48 failed near fits plus exact-collision development case 357166',jacobian_relative_error=rel,
        solver_sha256=hashlib.sha256((ROOT/'risley_lattice/gains.py').read_bytes()).hexdigest()),indent=2))
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
