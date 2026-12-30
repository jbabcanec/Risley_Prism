"""Test local injectivity despite coincident spectral generator magnitudes.

This is an oracle theorem audit at known simulation truth, NOT blind recovery.
The only injectivity claims come from closing interval certificates.
"""
from lisa_failure_probe import *
from risley_lattice.certify_det2 import certify_det2
from risley_lattice.fmodel import forward_iv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with args.output.open('x',encoding='utf-8') as out:
        for case in [29640,55086,128325,313904,73884,357166]:
            truth=case_at(case);y=vec2pat(truth)
            _,_,J,_,_=forward_iv(truth,np.zeros(18))
            s=np.linalg.svd(J*RG,compute_uv=False)
            cert=certify_det2(truth,y,eta=1e-12)
            result=dict(case=case,truth=truth.tolist(),speeds=truth[:3].tolist(),
                singular_values=s.tolist(),certificate=cert,
                scope='Oracle-center local injectivity audit, not blind recovery')
            out.write(json.dumps(result,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))+'\n');out.flush()
            print(case,truth[:3],s[-1],cert['ok'],cert.get('injective'),cert.get('reason'),flush=True)

if __name__=='__main__':main()
