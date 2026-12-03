"""Evaluate fixed-box proof bounds; never shrink the box or noise allowance.

Projections are proposals. The theorem output comes only from outward interval
jets. Run with --projection file.npz --key C_name. No optical fitting occurs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from validated_projection import certify, project, abs_upper, sum_up, up

ROOT = Path(__file__).resolve().parent
ETA = 1e-8  # The exact benchmark is 1/100000000; certify rounds this upward.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projection', type=Path, default=ROOT/'proposal_lp.npz')
    parser.add_argument('--key', default='C_lp')
    parser.add_argument('--output', type=Path, default=ROOT/'fixed_box_certificate.json')
    args = parser.parse_args()
    proposal = np.load(args.projection)
    C = proposal[args.key]
    data = np.load(ROOT/'interval_optics_enclosures.npz')
    Jlo, Jhi = data['center_jac_lo'], data['center_jac_hi']
    out = {'scope':'one unchanged saved witness box; no recovery experiment',
           'native_halfwidth_exact':'1/1000 in every coordinate',
           'hard_coordinate_noise_exact':'1/100000000',
           'nominal_record':'y0=F(theta0), prescribed witness; full perturbation family y0+h',
           'projection_file':args.projection.name, 'projection_key':args.key,
           'projection_entries':'exact binary64 dyadics',
           'physical_metadata':json.loads(str(data['metadata_json']))}
    for domain in ('center', 'box'):
        result = certify(C,Jlo,Jhi,data[domain+'_hess_lo'],data[domain+'_hess_hi'],ETA)
        record = {k: v.tolist() if isinstance(v,np.ndarray) else v
                  for k,v in result.items() if not k.startswith('projected')}
        record['scope'] = ('center differential diagnostic only; not a box certificate'
                           if domain=='center' else 'entire original closed native box')
        if domain=='center':
            record['center_tests_below_threshold'] = record.pop('passes')
        else:
            record['certificate_passes'] = record.pop('passes')
        out[domain]=record
        print(domain, {k:float(np.max(result[k])) for k in ('Z','H','noise','q','selfmap')}, flush=True)
    out['verdict'] = ('PASS_LOCAL_PROJECTED_FAMILY' if out['box']['certificate_passes']
                      else 'INCONCLUSIVE_FULL_BOX_BOUND')
    out['limits']='Not global coverage, physical existence for every error vector, or blind recovery.'
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(out['verdict'],args.output,flush=True)


if __name__=='__main__':
    main()
