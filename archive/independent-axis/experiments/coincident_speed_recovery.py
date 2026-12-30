"""Blind recovery check of six predeclared generator-collision cases."""
from lisa_failure_probe import *
from risley_lattice.collision import solve18_collision


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.output.open('x',encoding='utf-8') as out:
        for case in [29640,55086,128325,313904,73884,357166]:
            print('START',case,flush=True)
            truth=case_at(case);y=vec2pat(truth,1600,80);start=time.perf_counter()
            x,mse,how,info=solve18_collision(y)
            result=dict(case=case,T=80.,x18=None if x is None else x.tolist(),mse=mse,how=how,
                error=None if x is None else float(np.max(abs(x-truth))),
                generators=info.get('collision_generators'),trials=info.get('collision_trials'),
                mask=np.asarray(info.get('mask',np.ones(1600,bool))).tolist(),seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print({k:v for k,v in result.items() if k not in ('x18','mask','trials')},flush=True)

if __name__=='__main__':main()
