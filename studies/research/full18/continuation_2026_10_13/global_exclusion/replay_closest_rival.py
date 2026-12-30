"""Independent exact-rational replay of the exterior projection inequality.

Every cached binary64 endpoint and lambda entry becomes an exact Fraction.
This rechecks all signed projections from raw optical interval arrays, the
explicit lambda norm, rational prior clipping, input hashes and final Taylor
inequality. Optical enclosure validity remains the separately audited
interval compiler's obligation; no NumPy or floating summation enters the
replayed proof arithmetic.
"""
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
FULL18=ROOT.parent.parent


def rational_record(value):
    return Q(value['numerator'],value['denominator'])


def raw(value):return Q(float(value))


def projected(lam,low,high):
    low=low.reshape((400,-1));high=high.reshape((400,-1))
    result=[]
    for col in range(low.shape[1]):
        a=b=Q(0)
        for k,c in enumerate(lam):
            left,right=raw(low[k,col]),raw(high[k,col])
            assert left<=right
            if c>=0:a+=c*left;b+=c*right
            else:a+=c*right;b+=c*left
        result.append((a,b))
    return result


def check_contains(stored_lo,stored_hi,exact):
    low=stored_lo.ravel();high=stored_hi.ravel()
    assert len(low)==len(exact)
    for a,b,(left,right) in zip(low,high,exact):
        assert raw(a)<=left<=right<=raw(b)


def main():
    start=time.perf_counter();path=ROOT/'closest_rival_exclusion.json'
    claim=json.loads(path.read_text())
    for name,digest in claim['source_sha256'].items():
        assert hashlib.sha256((FULL18/name).read_bytes()).hexdigest()==digest,name
    cache=ROOT/'closest_rival_optical_enclosures.npz';z=np.load(cache)
    lam=[raw(v) for v in z['lambda']]
    assert len(lam)==400
    lam_norm=sum(map(abs,lam),Q(0))
    eta=rational_record(claim['observation_allowance'])
    assert eta==Q(1,100000000)
    radius=rational_record(claim['native_radius_before_prior_intersection'])
    assert radius==Q(1,1000)
    for i,row in enumerate(claim['box']):
        c=rational_record(row['center']);left=rational_record(row['lower']);right=rational_record(row['upper'])
        pl=rational_record(row['prior_lower']);ph=rational_record(row['prior_upper'])
        assert c==raw(z['candidate'][i])
        assert left==max(c-radius,pl) and right==min(c+radius,ph)
        assert pl<=left<=c<=right<=ph
    assert all(raw(v['lower'])>0 for v in claim['physical_guard_minima'].values())
    nominal=FULL18/'continuation_2026_10_12'/'curvature_certificate'/'interval_optics_enclosures.npz'
    nominal_z=np.load(nominal)
    assert np.array_equal(z['target_lower'],nominal_z['center_value_lo'])
    assert np.array_equal(z['target_upper'],nominal_z['center_value_hi'])
    # Residual subtraction is recomputed exactly, before signed summation.
    rlo=rhi=Q(0)
    for k,c in enumerate(lam):
        left=raw(z['center_value_lo'][k])-raw(z['target_upper'][k])
        right=raw(z['center_value_hi'][k])-raw(z['target_lower'][k])
        if c>=0:rlo+=c*left;rhi+=c*right
        else:rlo+=c*right;rhi+=c*left
    check_contains(z['projected_residual_lower'],z['projected_residual_upper'],[(rlo,rhi)])
    jac=projected(lam,z['center_jac_lo'],z['center_jac_hi'])
    hess=projected(lam,z['box_hess_lo'],z['box_hess_hi'])
    check_contains(z['projected_center_jac_lower'],z['projected_center_jac_upper'],jac)
    check_contains(z['projected_box_hess_lower'],z['projected_box_hess_upper'],hess)
    first=sum((max(abs(a),abs(b)) for a,b in jac),Q(0))
    second=sum((max(abs(a),abs(b)) for a,b in hess),Q(0))
    assert raw(claim['lambda_l1_upper'])>=lam_norm
    assert raw(claim['center_projected_jacobian_l1_upper'])>=first
    assert raw(claim['box_projected_hessian_entry_sum_upper'])>=second
    assert raw(claim['center_projected_residual_lower'])<=rlo
    assert raw(claim['observation_functional_error_upper'])>=eta*lam_norm
    separation=rlo-first-second/2
    margin=separation-eta*lam_norm
    assert raw(claim['whole_box_separation_lower'])<=separation
    assert raw(claim['strict_exclusion_margin_lower'])<=margin
    assert margin>0 and claim['status']=='EXCLUDED'
    out={'status':'PASS','arithmetic':'Exact fractions of binary64 dyadic endpoints and coefficients',
         'signed_projection_columns_recomputed':1+18+18*18,
         'exact_prior_clipping_verified':True,'exact_lambda_norm_verified':True,
         'strict_exclusion_inequality_verified':True,'input_hashes_verified':True,
         'optical_scope':'Cached optical enclosure validity is the separately audited compiler obligation',
         'exclusion_certificate_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'cache_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),
         'replay_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'elapsed_seconds':time.perf_counter()-start}
    (ROOT/'closest_rival_rational_replay.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)
    return out


if __name__=='__main__':main()
