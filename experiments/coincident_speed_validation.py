"""Recheck the two blind rescues and their scoped interval certificates."""
from lisa_failure_probe import *
from risley_lattice.collision import solve18_collision
from risley_lattice.fmodel import forward_point
from risley_lattice.certify_det2 import certify_det2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    records=[]
    for case in [29640,128325]:
        truth=case_at(case);y=vec2pat(truth,1600,80.)
        x,mse,how,info=solve18_collision(y)
        error=float(np.max(abs(x-truth)));assert error<1e-3
        assert np.isclose(np.mean((vec2pat(x,1600,80.)[info['mask']]-y[info['mask']])**2),mse,rtol=1e-8,atol=1e-28)
        _,_,full_margins=forward_point(x,1600,80.)
        cert=certify_det2(x,y[:200],eta=1e-8,smask=info['mask'][:200])
        assert cert['ok'] and cert['injective']
        assert np.all(abs(x-truth)<=cert['b'])
        assert np.all(abs(x-truth)/RG<=cert['r_close'])
        record=dict(case=case,error=error,mse=mse,route=how,x18=x.tolist(),
            full_80s_unmasked_margins=full_margins,certificate_10s_retained=cert,
            truth_covered=True,truth_in_local_box=True)
        records.append(record)
        print(case,error,'full physical margins pass; subset certificate covers',flush=True)
    for pattern,kwargs in [(np.zeros((20,2)),{}),(np.full((200,2),np.nan),{}),
                           (np.zeros((200,2)),{'max_nfev':0}),(np.zeros((200,2)),{'mse_stop':-1})]:
        try:solve18_collision(pattern,**kwargs)
        except ValueError:pass
        else:raise AssertionError('Invalid input accepted')
    result=dict(records=records,input_guards_passed=True,
        source_sha256=hashlib.sha256((ROOT/'risley_lattice/collision.py').read_bytes()).hexdigest())
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))
    print('PASS collision recovery, physical scope, conditional bounds, input guards',flush=True)

if __name__=='__main__':main()
