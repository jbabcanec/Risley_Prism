"""Integration/physical-certificate checks for the archived failure follow-up."""
from lisa_failure_probe import *
from risley_lattice.model import battery_cases
from risley_lattice.windowed import solve18_windowed
from risley_lattice.certify_det2 import certify_det2
from risley_lattice.solve import solve18


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.output.open('x',encoding='utf-8') as out:
        # Paired mode union: these are development integration checks, not held out.
        for case in [37551,199242,274881,515381,476502]:
            truth=case_at(case);y=vec2pat(truth,1600,80)
            x,mse,how,info=solve18_windowed(y)
            error=float(np.max(abs(x-truth)))
            assert error<1e-3,(case,error)
            assert abs(mse-np.mean((vec2pat(x,1600,80)[info['mask']]-y[info['mask']])**2))<1e-20
            # Existing second-order API is standard-grid only. Explicitly certify
            # a genuine first-200-sample subset, never silently pass it 80-s data.
            cert=certify_det2(x,y[:200],eta=1e-8,smask=info['mask'][:200])
            if cert['ok']:
                cert['truth_covered']=bool(np.all(abs(x-truth)<=cert['b']))
                cert['truth_in_local_box']=bool(np.all(abs(x-truth)/RG<=cert['r_close']))
                assert cert['truth_covered'] and cert['truth_in_local_box']
            result=dict(case=case,error=error,mse=mse,how=how,x18=x.tolist(),
                certificate_grid=dict(n_points=200,time_limit=10.,eta=1e-8),certificate=cert)
            out.write(json.dumps(result,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))+'\n');out.flush()
            print(case,error,how,'certificate',cert['ok'],cert.get('reason',''),flush=True)
        # Existing API has retained its default; exercise canonical known successes.
        for case in [1,11,30]:
            truth=battery_cases()[case-1];y=vec2pat(truth)
            x,mse,how,info=solve18(y,completion='hybrid')
            error=float(np.max(abs(x-truth)));assert error<1e-3,(case,error)
            result=dict(standard_seed2026_case=case,error=error,mse=mse,how=how)
            out.write(json.dumps(result)+'\n');out.flush();print(result,flush=True)
        for pattern,kwargs in [(np.zeros((20,2)),{}),(np.full((200,2),np.nan),{}),
                               (np.zeros((200,2)),{'prefix_points':20}),
                               (np.zeros((200,2)),{'frontend':'bad'})]:
            try:solve18_windowed(pattern,**kwargs)
            except ValueError:pass
            else:raise AssertionError('Invalid windowed input accepted')
        print('PASS integration, standard API regressions, physical scope, invalid inputs',flush=True)

if __name__=='__main__':main()
