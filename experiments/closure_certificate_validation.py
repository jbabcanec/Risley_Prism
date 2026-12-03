"""Independent full-record physical replay and scoped error-bound checks."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_point
from risley_lattice.certify_det import data_floor
from risley_lattice.certify_det2 import certify_det2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();base=ROOT/'experiments/results/lisa_2026_09_10'
    sources=[('ladder_integration_v1.jsonl',357166),('weak_line_recovery_v1.jsonl',649657),
        ('gain_refinement_v1.jsonl',674223),('residual_frequency_v1.jsonl',723421)]
    with args.output.open('x',encoding='utf-8') as out:
        for name,case in sources:
            row=next(r for r in load_rows(base/name) if r['case']==case)
            x=np.array(row['x18']);truth=case_at(case);y=vec2pat(truth,1600,80.)
            err=abs(x-truth);assert err.max()<1e-3
            _,_,margins=forward_point(x,1600,80.)
            eta=max(2*data_floor(truth,y[:200]),1e-12)
            cert=certify_det2(x,y[:200],eta=eta)
            inside=bool(cert['ok'] and np.all(err/RG<=cert['r_close']))
            covered=bool(cert['ok'] and np.all(err<=cert['b']))
            if inside:assert covered,'Violation of conditional error bound'
            r=dict(case=case,source=name,error=float(err.max()),full_80s_physical=margins,
                certificate_10s_all_samples=cert,eta=eta,truth_in_box=inside,truth_covered=covered,
                scope='Local prefix certificate; synthetic data-error allowance from interval truth evaluation')
            out.write(json.dumps(r,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else float(a))+'\n');out.flush()
            print(case,cert['ok'],cert.get('reason'),inside,covered,eta,flush=True)


if __name__=='__main__':main()
