"""Exact rational replay of both fixed-record ambiguity comparisons.

Does not import the proposer or certificate builder. Outward optical bounds
remain under the frozen interval compiler's separately stated arithmetic
contract; this replay checks their use, all source hashes and exact priors.
"""
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
FULL18=ROOT.parent.parent
PRIOR=[('-3.5','3.5')]*3+[('-18','18')]*6+[('1.3','1.8')]*3
PRIOR += [('-25','25')]*2+[('-5','5')]*2+[('2','15'),('50','200')]


def readq(v):return Q(v['numerator'],v['denominator'])
def raw(v):return Q(float(v))


def run():
    path=ROOT/'ambiguity_certificate.json'
    claim=json.loads(path.read_text())
    for name,digest in claim['source_sha256'].items():
        assert hashlib.sha256((FULL18/name).read_bytes()).hexdigest()==digest,name
    assert claim['status']=='VALIDATED_AMBIGUITY'
    z=np.load(ROOT/'ambiguity_optical_enclosures.npz')
    nominal=np.load(FULL18/'continuation_2026_10_12'/'curvature_certificate'/'interval_optics_enclosures.npz')
    assert np.array_equal(z['target_lower'],nominal['center_value_lo'])
    assert np.array_equal(z['target_upper'],nominal['center_value_hi'])
    eta=readq(claim['observation_allowance']);accuracy=readq(claim['target_native_accuracy'])
    assert eta==Q('0.000002154') and accuracy==Q(1,1000)
    values=[];points=[]
    for index,row in enumerate(claim['points']):
        theta=[readq(v) for v in row['theta_exact_dyadics']]
        assert all(c==raw(v) for c,v in zip(theta,z[f'point_{index}_theta']))
        assert len(theta)==18
        assert all(Q(a)<=c<=Q(b) for c,(a,b) in zip(theta,PRIOR))
        assert all(raw(v['lower'])>0 for v in row['physical_guard_minima'].values())
        lo=z[f'point_{index}_value_lower'];hi=z[f'point_{index}_value_upper']
        assert len(lo)==len(hi)==400
        bounds=[]
        for a,b,c,d in zip(lo,hi,z['target_lower'],z['target_upper']):
            a,b,c,d=map(raw,(a,b,c,d))
            assert a<=b and c<=d
            bounds.append(max(abs(a-d),abs(b-c)))
        maximum=max(bounds)
        assert maximum==readq(row['record_distance_upper_exact'])
        assert maximum<=raw(row['record_distance_upper_rounded'])<eta
        assert row['record_distance_argmax']==bounds.index(maximum)
        points.append(theta);values.append((lo,hi))
    assert len(points)==2
    separation=abs(points[0][17]-points[1][17])
    assert separation==readq(claim['parameter_separation_exact'])>2*accuracy
    assert separation/2==readq(claim['minimax_error_lower_exact'])>accuracy
    al,ah=values[0];bl,bh=values[1]
    half=max(max(abs(raw(a)-raw(d)),abs(raw(b)-raw(c))) for a,b,c,d in zip(al,ah,bl,bh))/2
    assert half==readq(claim['midpoint_record_allowance_sufficient_exact'])
    assert half<=raw(claim['midpoint_record_allowance_sufficient_rounded'])
    output={'status':'PASS','arithmetic':'Exact Fraction comparisons of cached dyadic interval endpoints',
            'all_800_fixed_record_coordinate_inequalities_verified':True,
            'both_original_priors_and_strict_guards_verified':True,
            'd_separation_exceeds_twice_native_accuracy':True,
            'fixed_nominal_record_allowance':'0.000002154',
            'certificate_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'scope':'A rigorous upper obstruction on achievable .001 native accuracy for this nominal record; not a claim this is the exact optimal threshold.'}
    (ROOT/'ambiguity_replay.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':run()
