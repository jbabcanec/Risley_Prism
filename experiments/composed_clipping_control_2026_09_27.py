"""Exact comparison controls and read-only audit of the frozen five-degree cover.

No optical forward model, rotor-time sequence, or physical inverse is called.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.composed_clipping_certificate_2026_09_27 import (
    certify,comparison,dot,rate_bracket,verify_witness)
from risley_lattice.validated_arithmetic import DyadicContext


def encode(x):
    if isinstance(x,F):return {'exact':str(x),'approx':float(x)}
    if isinstance(x,dict):return {k:encode(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [encode(v) for v in x]
    return x


def synthetic_controls():
    Z=(F(0),)*3
    wide=(F(650),F(208000),F(13000))
    examples={
        'zero':((Z,Z,Z),(0,0,0),'STRICT_WEIGHTED_CONTRACTION'),
        'identity_equality':(((1,0,0),(0,1,0),(0,0,1)),(0,0,0),'NO_STRICT_WEIGHTED_ENVELOPE'),
        'nonnormal_nilpotent':(((0,2,0),(0,0,2),Z),(0,0,0),'STRICT_WEIGHTED_CONTRACTION'),
        'clipping_creates_feedback':(((0,1,0),Z,Z),(2,0,0),'NO_STRICT_WEIGHTED_ENVELOPE'),
        'optimized_composition_rescue':((Z,(0,0,F(1,13200)),Z),wide,'STRICT_WEIGHTED_CONTRACTION'),
        'third_to_first_threshold':(((0,0,F(1,8658000)),Z,Z),wide,'NO_STRICT_WEIGHTED_ENVELOPE'),
        'near_one_below':(((F(999999,1000000),0,0),Z,Z),(0,0,0),'STRICT_WEIGHTED_CONTRACTION'),
        'near_one_above':(((F(1000001,1000000),0,0),Z,Z),(0,0,0),'NO_STRICT_WEIGHTED_ENVELOPE'),
    }
    answers={}
    for name,(M,L,status) in examples.items():
        cert=certify(M,L)
        assert cert['status']==status and verify_witness(M,L,cert)
        # Independent direct-recursion control of the flattened policy rows.
        x=tuple(map(F,(2,3,5)))
        mx=tuple(dot(tuple(map(F,row)),x) for row in M)
        y1=mx[0];y2=max(mx[1],F(L[0])*y1)
        y3=max(mx[2],F(L[1])*y1+F(L[2])*y2)
        assert comparison(M,L,x)==(y1,y2,y3)
        answers[name]=dict(matrix=M,couplings=L,certificate=cert)
    rescue=answers['optimized_composition_rescue']
    M,L=rescue['matrix'],rescue['couplings']
    W=(F(1),F(650),F(8658000))
    assert max(dot(row,W)/W[i] for i,row in enumerate(M))==F(111,110)>1
    assert rescue['certificate']['certified_rate']==F(65,66)<1
    bracket=rate_bracket(M,L,steps=10)
    assert bracket['lower_endpoint']<=F(65,66)<bracket['upper_endpoint']
    rescue['rate_bracket']=bracket
    rescue['update_rate_in_previous_universal_weights']=F(111,110)
    # Scale invariance, with all quantities explicitly in matching units.
    scales=(F(2),F(3),F(5))
    scaled_M=tuple(tuple(F(M[i][j])*scales[j]/scales[i] for j in range(3)) for i in range(3))
    scaled_L=(L[0]*scales[0]/scales[1],L[1]*scales[0]/scales[2],L[2]*scales[1]/scales[2])
    changed=dict(rescue['certificate'])
    changed['weights']=tuple(changed['weights'][i]/scales[i] for i in range(3))
    assert verify_witness(scaled_M,scaled_L,changed)
    corrupted=dict(rescue['certificate']);corrupted['certified_rate']=F(0)
    assert not verify_witness(M,L,corrupted)
    bad=dict(answers['identity_equality']['certificate']);bad['nonnegative_vector']=(F(0),)*3
    assert not verify_witness(examples['identity_equality'][0],(0,0,0),bad)
    boolean_policy=dict(answers['identity_equality']['certificate'])
    boolean_policy['policy_indices']=(False,0,0)
    malformed=(None,{},[],{'threshold':None},dict(rescue['certificate'],weights=None),
               boolean_policy)
    assert all(not verify_witness(M,L,value) for value in malformed)
    assert not verify_witness(None,L,rescue['certificate'])
    return answers


def saved_cover_audit():
    path=ROOT/'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_affine_cover4.json'
    expected='5e190a04e2623105af5517b61d5e0550415cb04ef40a644b99f13f91ebca8264'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==expected
    data=json.loads(path.read_text())
    assert data['status']=='PASS' and len(data['leaves'])==637 and not data['pending']
    ctx=DyadicContext(160)
    out=[]
    for leaf in data['leaves']:
        c=leaf['certificate']
        radii=tuple(F(x['exact']) for x in c['relative_slope_radii'])
        factor2=F(c['joint_source_eliminated_data_gain_squared_upper']['exact'])*F(211,400)
        q2=F(c['squared_contraction_upper']['exact'])
        assert q2==factor2*sum(r*r for r in radii) and q2<1
        rho2=factor2*sum(radii)**2
        # M=one*c^T is the exact absolute matrix from retained column-norm
        # bounds, and its Perron root is sum(c). This strict rational test
        # proves no weighted-max contraction from this matrix on every leaf.
        assert rho2>1
        out.append(dict(path=leaf['path'],euclidean_squared_rate=q2,
                        optimal_absolute_matrix_squared_rate=rho2,
                        relative_slope_radii=radii))
    best=min(out,key=lambda r:r['optimal_absolute_matrix_squared_rate'])
    worst=max(out,key=lambda r:r['optimal_absolute_matrix_squared_rate'])
    worst_old=max(out,key=lambda r:r['euclidean_squared_rate'])
    root_interval=lambda x: (ctx.interval(x).sqrt().lower,ctx.interval(x).sqrt().upper)
    # One exact algorithmic replay on the first leaf, using an outward
    # rational factor; all 637 impossibility conclusions already use the
    # exact squared spectral-root test above.
    first=data['leaves'][0]['certificate']
    factor2=F(first['joint_source_eliminated_data_gain_squared_upper']['exact'])*F(211,400)
    factor_hi=ctx.interval(factor2).sqrt().upper
    row=tuple(factor_hi*F(x['exact']) for x in first['relative_slope_radii'])
    witness=certify((row,row,row))
    assert witness['status']=='NO_STRICT_WEIGHTED_ENVELOPE'
    return dict(input_report=str(path.relative_to(ROOT)),input_sha256=digest,
        leaves_rechecked=len(out),old_euclidean_certificates_preserved=637,
        absolute_matrix_weighted_max_certificates=0,
        absolute_matrix_weighted_max_obstructions=637,
        best_optimal_absolute_matrix_rate=root_interval(best['optimal_absolute_matrix_squared_rate']),
        worst_optimal_absolute_matrix_rate=root_interval(worst['optimal_absolute_matrix_squared_rate']),
        worst_old_euclidean_rate=root_interval(worst_old['euclidean_squared_rate']),
        best_leaf=best,worst_leaf=worst,first_leaf_exact_obstruction=witness,
        per_leaf=out,
        matrix_coordinate_system='v_i=c_i*A_i, physical centers retained at fixed hardware',
        clipping_couplings_on_saved_five_degree_rectangle=(0,0,0),
        no_claim_that_the_true_optical_map_is_noncontractive=True,
        information_lost='collective signed/covariance structure replaced by absolute per-entry bounds')


def main():
    report=dict(status='PASS',synthetic=synthetic_controls(),saved_cover=saved_cover_audit(),
                optical_forward_evaluations=0,optical_inverse_iterations=0)
    sources=(Path(__file__),ROOT/'risley_lattice/composed_clipping_certificate_2026_09_27.py',
             ROOT/'risley_lattice/validated_arithmetic.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/composed_clipping.json'
    output.write_text(json.dumps(encode(report),indent=2)+'\n',encoding='utf-8')
    print('PASS: exact composed-map contraction/obstruction certificates, including equality.')
    print('Saved five-degree audit: 637 Euclidean passes; 0 absolute-matrix weighted-max passes.')
    print(output)


if __name__=='__main__':main()
