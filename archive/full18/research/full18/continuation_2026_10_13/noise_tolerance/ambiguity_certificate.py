"""Validate two strictly physical systems precluding .001 native accuracy.

Only the proposal is floating optimization. Proof uses exact dyadic parameter
values, outward interval optics, and rational endpoint comparisons. Both
records are compared against the SAME preserved exact nominal-record bounds.
"""
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
FULL18=ROOT.parent.parent
CERT=FULL18/'continuation_2026_10_12'/'curvature_certificate'
sys.path.insert(0,str(ROOT.parent/'global_exclusion'))
from exterior_interval_optics import evaluate_exterior,PRIOR


def rational(v):
    return {'numerator':v.numerator,'denominator':v.denominator}


def raw(v):return Q(float(v))


def upper_float(v):
    f=float(v)
    return f if raw(f)>=v else float(np.nextafter(f,np.inf))


def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    proposals=json.loads((ROOT/'ambiguity_proposals.json').read_text())
    selected=proposals['proposals'][:2]
    targetfile=CERT/'interval_optics_enclosures.npz'
    target=np.load(targetfile)
    tlo=target['center_value_lo'];thi=target['center_value_hi']
    arrays={'target_lower':tlo,'target_upper':thi}
    eta=Q('0.000002154')
    result={'schema':'fixed-record-ambiguity-v1','status':'VALIDATED_AMBIGUITY',
            'scope':'Two strictly physical original-prior systems fit the same nominal coupled-vector record within the stated hard coordinate allowance. Their d separation exceeds .002, precluding any single estimate with .001 accuracy in every native coordinate.',
            'nominal_record':'Preserved exact theta0 coupled record at ideal times k/20, k=0,...,199',
            'observation_allowance':rational(eta),'target_native_accuracy':rational(Q(1,1000)),
            'length_units':'Native model units; no physical unit conversion asserted.',
            'coordinate_order':proposals['coordinates'],'points':[]}
    point_values=[]
    for number,proposal in enumerate(selected):
        theta=np.array(proposal['theta']);enclosure=evaluate_exterior(theta,Q(0))
        assert enclosure['prior_containment_exact']
        assert all(row['lower']>0 for row in enclosure['guards'].values())
        low,high=enclosure['value'].lo,enclosure['value'].hi
        radii=[max(abs(raw(l)-raw(b)),abs(raw(h)-raw(a))) for l,h,a,b in zip(low,high,tlo,thi)]
        radius=max(radii)
        assert radius<eta
        arrays[f'point_{number}_theta']=theta
        arrays[f'point_{number}_value_lower']=low
        arrays[f'point_{number}_value_upper']=high
        point_values.append((low,high))
        result['points'].append({'theta_exact_dyadics':[rational(raw(v)) for v in theta],
                                 'theta_float':theta.tolist(),'native_prior_containment_exact':True,
                                 'physical_guard_minima':enclosure['guards'],
                                 'record_distance_upper_exact':rational(radius),
                                 'record_distance_upper_rounded':upper_float(radius),
                                 'record_distance_argmax':int(np.argmax([float(v) for v in radii])),
                                 'all_400_residual_coordinates_within_allowance':True})
    a,b=[point['theta_exact_dyadics'] for point in result['points']]
    aa=Q(a[17]['numerator'],a[17]['denominator'])
    bb=Q(b[17]['numerator'],b[17]['denominator'])
    separation=abs(aa-bb)
    assert separation>Q(2,1000)
    result['separated_coordinate']='d'
    result['parameter_separation_exact']=rational(separation)
    result['parameter_separation_rounded']=float(separation)
    result['minimax_error_lower_exact']=rational(separation/2)
    result['nominal_compatible_set_diameter_exceeds_twice_target']=True
    # The exact midpoint of the two forward records is a SECOND record,
    # not silently substituted for the nominal record in the main result.
    al,ah=point_values[0];bl,bh=point_values[1]
    pairradius=max(max(abs(raw(a)-raw(d)),abs(raw(b)-raw(c))) for a,b,c,d in zip(al,ah,bl,bh))/2
    result['midpoint_record_allowance_sufficient_exact']=rational(pairradius)
    result['midpoint_record_allowance_sufficient_rounded']=upper_float(pairradius)
    result['midpoint_record_scope']='Separate existence-of-an-ambiguous-record result; the primary assertion uses the unchanged nominal record.'
    cache=ROOT/'ambiguity_optical_enclosures.npz'
    np.savez_compressed(cache,**arrays)
    paths=[Path(__file__),ROOT/'ambiguity_proposal.py',ROOT/'ambiguity_proposals.json',cache,
           ROOT.parent/'global_exclusion'/'exterior_interval_optics.py',
           CERT/'interval_optics.py',targetfile]
    result['source_sha256']={str(p.relative_to(FULL18)).replace('\\','/'):hashfile(p) for p in paths}
    out=ROOT/'ambiguity_certificate.json'
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','observation_allowance','parameter_separation_rounded',
                                               'midpoint_record_allowance_sufficient_rounded']},indent=2))
    for point in result['points']:print('nominal residual upper',point['record_distance_upper_rounded'])


if __name__=='__main__':run()
