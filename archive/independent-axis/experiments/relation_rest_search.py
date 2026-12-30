"""Data-only glass/geometry restarts for the remaining collision development case."""
from lisa_failure_probe import *
from risley_lattice.relations import fit_speed_relation
from risley_lattice.angles import nominal_rest,proj_phases,angle_init
from risley_lattice.separable import trf_separable
from concurrent.futures import ProcessPoolExecutor,as_completed


def trial(spec):
    case,ng,dw,base,B=spec;truth=case_at(case);y=vec2pat(truth,1600,80.)
    speeds=np.asarray(base)[:3];rest=nominal_rest(y[:200]);rest[:3]=ng;rest[3]=dw
    length=6+9+2*rest[4]+dw
    rest[5:7]=np.clip(np.rad2deg(np.arctan(y[:200].mean(0)/length)),-24,24)
    phase,amp=proj_phases(y[:200],speeds);ax,ay,_=angle_init(speeds,phase,amp,rest)
    # Signed counter-rotation has separate observed complex lines; no amplitude
    # halving is needed when the two fundamentals are at opposite frequencies.
    x0=np.clip(np.r_[speeds,ax,ay,rest],LO,HI);start=time.perf_counter()
    x,mse,info=fit_speed_relation(x0,y[:200],B,max_nfev=1000)
    prefix_mse=mse
    x,mse,_=fit_speed_relation(x,y,B,max_nfev=300)
    x,mse=trf_separable(x,y.ravel(),np.ones(3200,bool),LO,HI,max_nfev=120,n_pts=1600,time_limit=80.)
    return dict(case=case,glass_start=ng,distance_start=dw,x18=x.tolist(),prefix_mse=prefix_mse,
        mse=mse,error=float(np.max(abs(x-truth))),seconds=time.perf_counter()-start,relation_fit=info)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    row=next(r for r in load_rows(ROOT/'experiments/results/lisa_2026_09_10/relation_recovery_v1.jsonl') if r['case']==357166)
    x=np.array(row['x18']);i,j=min(((i,j) for i in range(3) for j in range(i+1,3)),key=lambda p:abs(abs(x[p[0]])-abs(x[p[1]])))
    k=next(z for z in range(3) if z not in (i,j));B=np.zeros((3,2));B[k,0]=1;B[i,1]=1;B[j,1]=np.sign(x[i]*x[j])
    specs=[(row['case'],ng,dw,x.tolist(),B.tolist()) for ng in (1.35,1.55,1.75) for dw in (80.,175.)]
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(trial,s) for s in specs]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k!='x18'},flush=True)


if __name__=='__main__':main()
