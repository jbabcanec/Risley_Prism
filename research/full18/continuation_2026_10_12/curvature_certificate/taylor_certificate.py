"""Integrated Taylor and weighted-norm proof on the entire fixed native box.

Exact constants: native scale1/1000, normalized box[-1,1]^18, noise1/10^8.
The contraction norm may have weights; those weights NEVER change the box.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from validated_projection import project, abs_upper, sum_up, up, down
from interval_optics import COORDINATES

ROOT=Path(__file__).resolve().parent


def nonnegative_dot(A,v):
    return sum_up(up(A*v[None,:]),axis=1)


def compact_contribution(C,lo,hi,indices):
    """Absolute signed projected polynomial contributions to image and Dmap.

    Raw pth derivatives in sorted multiindices have Taylor coefficient
    1/(multiplicity-factorials). A monomial coefficient b contributes |b|
    to its image bound and count(j)*|b| to derivative-column j.
    """
    pl,pu=project(C,lo,hi)
    ab=abs_upper(pl,pu)
    image=np.zeros(C.shape[0]); derivative=np.zeros((C.shape[0],18))
    for k,index in enumerate(indices):
        counts=np.bincount(index,minlength=18)
        factorial=math.prod(math.factorial(int(n)) for n in counts)
        coefficient=up(ab[:,k]/factorial)
        image=up(image+coefficient)
        derivative=up(derivative+up(coefficient[:,None]*counts[None,:]))
    return image,derivative


def weight_certificate(K):
    # A numerical eigenvector is a proposal only; all inequalities below
    # are checked with outward elementary arithmetic on its exact dyadics.
    eigenvalues,eigenvectors=np.linalg.eig(K)
    index=int(np.argmax(np.real(eigenvalues)))
    v=np.abs(np.real(eigenvectors[:,index]))
    if np.min(v)<=0 or not np.all(np.isfinite(v)):
        v=np.ones(18)
    v=v/np.min(v)
    Kv=nonnegative_dot(K,v)
    ratio=up(Kv/v)
    return v,ratio,float(np.max(ratio))


def fixed_point_error(K,noise):
    """Verified supersolution for |xhat(h)|<=K|xhat(h)|+noise."""
    v=np.linalg.solve(np.eye(18)-K,noise)
    if np.any(v<0) or not np.all(np.isfinite(v)):
        return None
    for inflation in (1e-8,1e-6,1e-4,.01,.1):
        candidate=up(v*(1+inflation)+1e-15)
        rhs=up(nonnegative_dot(K,candidate)+noise)
        if np.all(rhs<=candidate):
            return candidate
    return None


def evaluate(C,radial_order=2):
    if C.shape!=(18,400) or not np.all(np.isfinite(C)):
        raise ValueError('projection must have 18 finite rows and all 400 columns')
    iv=np.load(ROOT/'interval_optics_enclosures.npz')
    metadata=json.loads(str(iv['metadata_json']))
    assert metadata['center']['radius']==0 and metadata['center']['offset'] is None
    assert metadata['box']['radius']==1 and metadata['box']['offset'] is None
    assert metadata['box']['coordinates']==COORDINATES
    tj=np.load(ROOT/'center_third_enclosures.npz')
    jlo,jhi=project(C,iv['center_jac_lo'],iv['center_jac_hi'])
    defect=abs_upper(down(np.eye(18)-jhi),up(np.eye(18)-jlo))
    Z=sum_up(defect)
    L=sum_up(np.abs(C))
    noise=up(L*np.nextafter(1e-8,np.inf))
    i,j=np.triu_indices(18)
    image2,K2=compact_contribution(C,iv['center_hess_lo'][:,i,j],
                                  iv['center_hess_hi'][:,i,j],np.array([i,j]).T)
    image3,K3=compact_contribution(C,tj['third_lower'],tj['third_upper'],tj['triples'])
    contributions={'quadratic_image':image2,'cubic_image':image3}
    image=up(up(noise+Z)+up(image2+image3))
    K=up(up(defect+K2)+K3)
    if radial_order==3:
        fj=np.load(ROOT/'center_fourth_enclosures.npz')
        image4,K4=compact_contribution(C,fj['fourth_lower'],fj['fourth_upper'],fj['quartets'])
        contributions['quartic_image']=image4
        image=up(image+image4);K=up(K+K4)
    name='radial_optics_enclosures.npz' if radial_order==2 else 'radial3_optics_enclosures.npz'
    radial=np.load(ROOT/name)
    rm=json.loads(str(radial['metadata_json']))
    assert rm['radius']==1 and rm['offset'] is None and rm['order']==radial_order
    assert rm['coordinates']==COORDINATES
    assert rm['direction_lower']==[-1.0]*18 and rm['direction_upper']==[1.0]*18
    raw=abs_upper(radial[f'c{radial_order}_hess_lo'],radial[f'c{radial_order}_hess_hi'])
    _,R=project(np.abs(C),raw,raw)
    remainder_rows=sum_up(sum_up(R,2),1)
    image_tail=up(remainder_rows/((radial_order+1)*(radial_order+2)))
    Ktail=up(sum_up(R,2)/(radial_order+1))
    image=up(image+image_tail);K=up(K+Ktail)
    weights,ratios,q=weight_certificate(K)
    passes=bool(q<1 and np.all(image<=1))
    error=fixed_point_error(K,noise) if passes else None
    result={'scope':'full unchanged native +/-1/1000 box, all400 real coordinates',
            'coordinate_order':COORDINATES,
            'eta_exact':'1/100000000','scale_exact':'1/1000',
            'nominal_record':'y0=F(theta0) of prescribed witness; all ||h||inf<=eta',
            'contraction_weights_change_domain':False,
            'arithmetic':'outward binary64 elementary operations; interval optical jets',
            'Z':Z,'noise':noise,'L':L,'radial_order':radial_order,
            **contributions,'tail_image':image_tail,'selfmap_rows':image,
            'derivative_majorant':K,'weights':weights,'weighted_ratios':ratios,
            'q_upper':q,'selfmap_max':float(np.max(image)),
            'passes':passes,'normalized_fixed_point_error':error,
            'native_fixed_point_error':None if error is None else up(error*np.nextafter(.001,np.inf)),
            'limits':'Local projected family only; full compatibility and global coverage are separate.'}
    return result


def jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--projection',type=Path,default=ROOT/'proposal_lp_third.npz')
    parser.add_argument('--key',default='C_lp')
    parser.add_argument('--radial-order',type=int,choices=[2,3],default=2)
    parser.add_argument('--output',type=Path,default=ROOT/'taylor_certificate.json')
    args=parser.parse_args()
    C=np.load(args.projection)[args.key]
    result=evaluate(C,args.radial_order)
    result['projection_file']=args.projection.name;result['projection_key']=args.key
    inputs=[args.projection.resolve(),ROOT/'interval_optics_enclosures.npz',
            ROOT/'center_third_enclosures.npz',ROOT/'interval_optics.py',
            ROOT/'interval_third.py',ROOT/'interval_radial.py',
            ROOT/'validated_projection.py',Path(__file__).resolve()]
    if args.radial_order==3:
        inputs.extend([ROOT/'center_fourth_enclosures.npz',ROOT/'interval_fourth.py',
                       ROOT/'radial3_optics_enclosures.npz'])
    else:
        inputs.append(ROOT/'radial_optics_enclosures.npz')
    result['input_sha256']={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    args.output.write_text(json.dumps(jsonable(result),indent=2)+'\n')
    print({k:result[k] for k in ('passes','q_upper','selfmap_max')},flush=True)
    for name in ('noise','quadratic_image','cubic_image','quartic_image','tail_image'):
        if name in result:print(name,float(np.max(result[name])),flush=True)
    print('Saved',args.output,flush=True)


if __name__=='__main__':main()
