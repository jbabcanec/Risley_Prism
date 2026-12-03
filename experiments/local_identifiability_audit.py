"""Prove local identifiability on every physically admissible archived failure.

Known simulation parameters are theorem centers, not solver initializations.
The verified defect ||C J - I|| < 1 proves full column rank at the point;
the inverse function theorem then supplies a locally unique inverse for C F.
An explicit small-box check additionally supplies a quantitative neighborhood.
Neither statement is global uniqueness or blind numerical recovery.
"""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor
from risley_lattice.fmodel import forward_iv
from risley_lattice.certify_det import _box_E
from risley_lattice.ivx import MarginError, mm_slop, U, _up


def evaluate(row):
    start=time.perf_counter()
    x=np.asarray(row['truth']);mask=np.ones(200,bool)
    record=dict(case=row['case'],seed0=row['seed0'],center=x.tolist(),
        reference_unresolved=not row['accuracy_by_noise']['1e-05']['native_impossible'],
        exact_equal_speed_magnitudes=row['exact_equal_speed_magnitudes'])
    try:
        _,_,Jm,Jr,margins=forward_iv(x,np.zeros(18))
        J=Jm*RG
        C=np.linalg.pinv(J,rcond=1e-16);Ca=abs(C);m=len(J)
        Em=C@J-np.eye(18)
        E=_up(abs(Em)+Ca@(Jr*RG)*(1+4*m*U)+mm_slop(Ca,abs(J),m)+8*U*(abs(Em)+1))
        beta=float(_up(np.max(E.sum(axis=1))*(1+64*U)))
        record.update(point_full_rank=bool(beta<1),point_defect_bound=beta,
            point_defect_matrix=E.tolist(),point_margins=margins,
            preconditioner_sha256=hashlib.sha256(C.tobytes()).hexdigest(),
            explicit_box=None)
        if beta<1:
            for radius in (1e-12,1e-14,1e-16):
                try:
                    _,box_beta,box_margins=_box_E(C,Ca,x,np.full(18,radius),mask,400)
                except MarginError:continue
                if box_beta<1:
                    record['explicit_box']=dict(scaled_radius=radius,beta=box_beta,
                        native_radii=(RG*radius).tolist(),margins=box_margins)
                    break
    except Exception as exc:
        record.update(point_full_rank=False,runtime_error=repr(exc))
    record['seconds']=time.perf_counter()-start
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
    rows=[r for r in load_rows(source) if r['physical']['status']=='certified_admissible']
    rows.sort(key=identity_order)
    if args.limit:rows=rows[:args.limit]
    files=['experiments/local_identifiability_audit.py','risley_lattice/fmodel.py',
           'risley_lattice/certify_det.py','risley_lattice/ivx.py']
    manifest=dict(count=len(rows),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        n_points=200,T=10.,all_prefix_samples=True,
        criterion='Outward-rounded ||C J_scaled - I||_infinity < 1',
        scope='Oracle-center local identifiability only; no global uniqueness or blind recovery')
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    counts=Counter();start=time.perf_counter()
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(evaluate,rows,chunksize=8):
            out.write(json.dumps(record)+'\n');out.flush()
            counts['completed']+=1;counts['point_full_rank']+=record['point_full_rank']
            counts['explicit_box']+=record.get('explicit_box') is not None
            counts['runtime_errors']+='runtime_error' in record
            if counts['completed']%200==0 or counts['completed']==len(rows):
                summary=dict(counts,expected=len(rows),seconds=time.perf_counter()-start)
                args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
                print(summary,flush=True)


if __name__=='__main__':main()
