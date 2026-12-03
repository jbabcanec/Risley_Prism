"""Exploratory front-end ablation; proposals see observations, not truth."""
from lisa_failure_probe import *
from risley_lattice import spectral
from risley_lattice.lattice import lattice_fit as original_fit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=load_rows(args.input)
    with args.output.open('x',encoding='utf-8') as out:
        for row in rows:
            truth=np.asarray(row['truth']);T=row['T'];n=int(T/DT)
            y=vec2pat(truth,n,T);z=y[:,0]+1j*y[:,1];t=np.arange(n)*DT
            mask=spectral.deglitch_mask(y);zc=spectral.interp_masked(z,t,mask)
            modes={}
            for mode in ['fft','fft-sharp','pencil-sharp']:
                start=time.perf_counter()
                def fit(*a,**kw):
                    if mode.endswith('-sharp'):kw['sharp']=True
                    return original_fit(*a,**kw)
                spectral.lattice_fit=fit
                source=spectral.fft_lines if mode.startswith('fft') else None
                f,c,res=spectral.clean_lines(z,zc,t,mask,DT,max_lines=12,line_source=source)
                # Distance to nearest signed line: diagnostic, not used to choose proposals.
                dist=np.min(abs(truth[:3,None]-f[None,:]),axis=1)
                modes[mode]=dict(lines=f.tolist(),amps=abs(c).tolist(),res=float(res),
                    nearest_errors=dist.tolist(),seconds=time.perf_counter()-start)
            spectral.lattice_fit=original_fit
            result=dict(case=row['case'],truth_N=truth[:3].tolist(),modes=modes)
            out.write(json.dumps(result)+'\n');out.flush()
            print(json.dumps(result),flush=True)

if __name__=='__main__':main()
