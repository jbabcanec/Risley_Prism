"""Exclude one exterior box by a fixed signed linear functional and Taylor.

Let g(x)=lambda(F(c+x/1000)-y0), x in the prior-clipped unit cube. Outward
bounds g(0)>=R, ||Dg(0)||1<=A, sum_ij sup|Dijg|<=B give
g(x)>=R-A-B/2. If that exceeds eta||lambda||1, the whole box is incompatible
with the original 400 observation slabs. Lambda and c are fixed binary64
dyadics; lambda normalization is not assumed exact. This proves only this
specified neighborhood's exclusion, not global recovery.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import mpmath as mp
from exterior_interval_optics import ROOT,CERT,evaluate_exterior
from validated_projection import project,abs_upper,sum_up,down,up
from structural_rivals import forward


def main():
    started=time.perf_counter();results_path=ROOT/'structural_rivals_results.json'
    records=json.loads(results_path.read_text())
    candidate=min((r for r in records['results'] if r['outside_certified_box']),key=lambda r:r['residual_inf'])
    theta=np.asarray(candidate['candidate'])
    nominal_path=CERT/'interval_optics_enclosures.npz';nominal=np.load(nominal_path)
    ylo,yhi=nominal['center_value_lo'],nominal['center_value_hi']
    # Floating design only. All entries of the resulting frozen lambda are
    # treated as exact dyadics by the subsequent outward projection.
    residual=forward(theta)[0]-(ylo+yhi)/2
    lam=residual/np.sum(abs(residual));C=lam[None,:]
    point=evaluate_exterior(theta,Fraction(0))
    print('center enclosures ready',point['elapsed_seconds'],flush=True)
    box=evaluate_exterior(theta,Fraction(1,1000))
    print('whole clipped box enclosures ready',box['elapsed_seconds'],flush=True)
    rlo,rhi=project(C,down(point['value'].lo-yhi),up(point['value'].hi-ylo))
    jlo,jhi=project(C,point['jac'].lo,point['jac'].hi)
    hlo,hhi=project(C,box['hess'].lo,box['hess'].hi)
    first=sum_up(abs_upper(jlo,jhi),axis=1)[0]
    second=sum_up(sum_up(abs_upper(hlo,hhi),axis=2),axis=1)[0]
    lambda_norm=sum_up(abs(lam),axis=0)
    eta_upper=np.nextafter(float(Fraction(1,100000000)),np.inf)
    noise=up(eta_upper*lambda_norm)
    half_second=up(second/2)
    separation=down(down(rlo[0]-first)-half_second)
    margin=down(separation-noise)
    arrays={'lambda':lam,'candidate':theta,'target_lower':ylo,'target_upper':yhi,
            'projected_residual_lower':rlo,'projected_residual_upper':rhi,
            'projected_center_jac_lower':jlo,'projected_center_jac_upper':jhi,
            'projected_box_hess_lower':hlo,'projected_box_hess_upper':hhi}
    for label,data in [('center',point),('box',box)]:
        for name in ('value','jac','hess'):
            for side in ('lo','hi'):arrays[f'{label}_{name}_{side}']=getattr(data[name],side)
    cache_path=ROOT/'closest_rival_optical_enclosures.npz'
    np.savez_compressed(cache_path,**arrays)
    source_paths=[Path(__file__),ROOT/'exterior_interval_optics.py',ROOT/'structural_rivals.py',
                  CERT/'interval_optics.py',CERT/'validated_projection.py',nominal_path,results_path,cache_path]
    out={'schema':'fixed-exterior-neighborhood-exclusion-v1',
         'status':'EXCLUDED' if margin>0 else 'UNRESOLVED',
         'candidate_label':candidate['label'],'candidate_exact_binary64':theta.tolist(),
         'candidate_native_displacement_from_witness':candidate['max_native_displacement'],
         'nominal_record':'Original exact F(theta0), enclosed by unchanged center_value cache',
         'observation_allowance':{'numerator':1,'denominator':100000000},
         'native_radius_before_prior_intersection':{'numerator':1,'denominator':1000},
         'box':box['native_box'],'prior_containment_exact':box['prior_containment_exact'],
         'physical_guard_minima':box['guards'],'all_400_coordinates_enclosed':True,
         'sample_count':200,'coordinate_count':400,
         'lambda_interpretation':'Frozen binary64 entries are exact dyadic rationals; norm is explicitly bounded',
         'center_projected_residual_lower':float(rlo[0]),
         'center_projected_residual_upper':float(rhi[0]),
         'center_projected_jacobian_l1_upper':float(first),
         'box_projected_hessian_entry_sum_upper':float(second),
         'half_hessian_upper':float(half_second),'lambda_l1_upper':float(lambda_norm),
         'observation_functional_error_upper':float(noise),
         'whole_box_separation_lower':float(separation),'strict_exclusion_margin_lower':float(margin),
         'logic':'lambda(F(theta)-y0) >= R-A-B/2 > eta*||lambda||1 excludes every theta in the stated prior-clipped box',
         'scope_limit':'Only this concrete neighborhood is excluded; other exterior systems are unresolved by this certificate',
         'source_sha256':{str(p.relative_to(CERT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
         'elapsed_seconds':time.perf_counter()-started}
    (ROOT/'closest_rival_exclusion.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['status','center_projected_residual_lower',
         'center_projected_jacobian_l1_upper','box_projected_hessian_entry_sum_upper',
         'whole_box_separation_lower','observation_functional_error_upper',
         'strict_exclusion_margin_lower','elapsed_seconds']},indent=2),flush=True)
    return out


if __name__=='__main__':main()
