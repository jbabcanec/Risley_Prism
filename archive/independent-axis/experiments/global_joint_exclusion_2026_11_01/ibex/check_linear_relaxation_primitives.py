"""Algebraic and exact-rational controls; point sampling is not a proof."""
from fractions import Fraction as F
from copy import deepcopy
from math import factorial
from pathlib import Path
import hashlib,json,time
import linear_relaxation_primitives as p


def clean(poly):return {k:v for k,v in poly.items() if v}


def multiply(a,b):
    out={}
    for (i,j),x in a.items():
        for (k,l),y in b.items():out[i+k,j+l]=out.get((i+k,j+l),F(0))+x*y
    return clean(out)


def slack_product(row):
    result={(0,0):row['rhs']}
    for i,c in row['coefficients']:
        monomial={0:(1,0),1:(0,1),2:(1,1)}[i]
        result[monomial]=result.get(monomial,F(0))-c
    return clean(result)


def exact_trig_reference(x,terms=96):
    # Independent rational Taylor sum and global Lagrange remainders.
    sine=sum(((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(terms+1)),F(0))
    cosine=sum(((-1)**j*x**(2*j)/factorial(2*j) for j in range(terms+1)),F(0))
    se=abs(x)**(2*terms+2)/factorial(2*terms+2)
    ce=abs(x)**(2*terms+1)/factorial(2*terms+1)
    return (sine-se,sine+se),(cosine-ce,cosine+ce)


def main():
    started=time.perf_counter();algebra=[];certificates=[];rounding=[]
    for l,u,L,U in ((F(-2),F(3),F(-4),F(5)),(F(1,3),F(7,5),F(-2,7),F(5,9))):
        bounds=[(l,u),(L,U),(F(-20),F(20))];rows=p.relax('*',2,0,1,bounds)
        expected=[multiply({(1,0):1,(0,0):-l},{(0,1):1,(0,0):-L}),
                  multiply({(1,0):-1,(0,0):u},{(0,1):-1,(0,0):U}),
                  multiply({(1,0):-1,(0,0):u},{(0,1):1,(0,0):-L}),
                  multiply({(1,0):1,(0,0):-l},{(0,1):-1,(0,0):U})]
        assert [slack_product(row) for row in rows]==expected
        algebra.append('All four McCormick slacks factor into nonnegative interval factors')
        certificates.append(p.certify('*',2,0,1,bounds))
    square_bounds=[(F(-2,3),F(7,4)),(F(0),F(5))]
    sq=p.relax('*',1,0,0,square_bounds);m=sum(square_bounds[0])/2
    tangent=next(r for r in sq if r['rule']=='square:midpoint_tangent')
    assert dict(tangent['coefficients'])=={0:2*m,1:F(-1)} and tangent['rhs']==m*m
    algebra.append('Square midpoint tangent slack is exactly(x-midpoint)^2')
    division_bounds=[(-4,4),(-2,2),(-2,2)]
    div=p.relax('/',1,0,2,division_bounds);prod=p.relax('*',0,1,2,division_bounds)
    assert [(r['coefficients'],r['rhs']) for r in div]==[(r['coefficients'],r['rhs']) for r in prod]
    root=p.relax('sqrt',1,0,-1,[(0,9),(-3,3)])
    assert any(r['rule']=='sqrt:principal_nonnegative' and r['coefficients']==[(1,F(-1))] and r['rhs']==0 for r in root)
    algebra.append('Division rewrites a=z*b, sqrt rewrites a=z^2 and enforces principal z>=0')
    for kind,b in (('+',1),('-',1),('copy',-1),('neg',-1)):
        rows=p.relax(kind,2,0,b,[(-2,3),(-4,5),(-10,10)])
        assert rows[0]['rhs']==rows[1]['rhs']==0
        assert dict(rows[0]['coefficients'])=={i:-c for i,c in rows[1]['coefficients']}
    algebra.append('Affine relations are encoded as exact opposite inequalities')
    abs_bounds=[(F(-2,3),F(7,4)),(F(0),F(2))]
    ar=p.relax('abs',1,0,-1,abs_bounds);chord=ar[2];co=dict(chord['coefficients'])
    for sign,ends in ((-1,(abs_bounds[0][0],F(0))),(1,(F(0),abs_bounds[0][1]))):
        # The residual is affine on each half interval; nonnegative endpoint
        # slacks therefore certify it throughout that half interval.
        assert all(chord['rhs']-co[0]*x-co[1]*(sign*x)>=0 for x in ends)
    algebra.append('Absolute-value secant certified on both affine branches')
    references=[]
    for x in (F(0),F(1,3),F(-2,5),F(13,10),F(77,5)):
        s,c,t,error=p.sincos_radians_point(x,96);rs,rc=exact_trig_reference(x)
        assert s[0]<=rs[0]<=rs[1]<=s[1] and c[0]<=rc[0]<=rc[1]<=c[1]
        references.append(dict(argument=str(x),sine=list(map(str,s)),cosine=list(map(str,c)),
            independent_rational_Taylor_intervals_contained=True,roundtrip_allowance=str(error)))
    trig=[]
    cases=[('sin',F(-1,3),F(1,3),None),('sin',F(0),F(13,10),'concave'),
           ('sin',F(-13,10),F(0),'convex'),('cos',F(-13,10),F(13,10),'concave'),
           ('tan',F(0),F(2,5),'convex'),('tan',F(-2,5),F(0),'concave')]
    for kind,lo,hi,shape in cases:
        bounds=[(lo,hi),(F(-10),F(10))];cert=p.certify(kind,1,0,-1,bounds)
        assert p.verify(kind,1,0,-1,bounds,cert)
        assert cert['trigonometric_justification']['curvature_shape']==shape
        if shape:assert any(shape+'_chord' in r['rule'] for r in cert['exact_rows'])
        trig.append(dict(kind=kind,interval=[str(lo),str(hi)],shape=shape,rows=len(cert['exact_rows'])))
        certificates.append(cert)
    zero_strip=p.relax('sin',1,0,-1,[(F(-1,3),F(1,3)),(-2,2)])
    assert zero_strip[0]['coefficients']==[(0,F(-1)),(1,F(1))] and zero_strip[0]['rhs']==F(1,18)
    assert zero_strip[1]['coefficients']==[(0,F(1)),(1,F(-1))] and zero_strip[1]['rhs']==F(1,18)
    assert p.relax('tan',1,0,-1,[(-1,1),(-10,10)])==[]
    rounding_cases=[(p._row(((0,F(1,3)),(1,F(2,3))),F(1,7),'control'),[(-2,-1),(1,5)]),
                    (p._row(((0,F(1,2**1100)),),F(1,2**1100),'underflow'),[(-2,3)])]
    for row,bounds in rounding_cases:
        out=p.binary_outer(row,bounds);comp=out['coefficient_adjustments']
        correction=sum((r['rhs_correction'] for r in comp),F(0))
        assert out['exact_rhs_after_coefficient_compensation']==row['rhs']+correction
        assert out['rhs']>=row['rhs']+correction
        for item in comp:
            lo,hi=map(F,item['interval']);delta=item['coefficient_error']
            assert item['rhs_correction']==delta*(hi if delta>=0 else lo)
        assert all(F(float.fromhex(h))==dict(out['coefficients'])[i] for i,h in out['coefficient_hex'])
        assert F(float.fromhex(out['rhs_hex']))==out['rhs']
        rounding.append(p.plain(out))
    mutation=[];bounds=[(F(-1,3),F(2,5)),(-2,2)];cert=p.certify('sin',1,0,-1,bounds)
    for name in ('source','bound','rhs','coefficient','binary_rhs','point_derivative','drop_row'):
        bad=deepcopy(cert)
        if name=='source':bad['source_hashes']['fake']='0'*64
        elif name=='bound':bad['inputs']['node_bounds'][0][1][0]='-1/4'
        elif name=='rhs':bad['exact_rows'][0]['rhs']=str(F(bad['exact_rows'][0]['rhs'])-1)
        elif name=='coefficient':bad['exact_rows'][0]['coefficients'][0][1]='100'
        elif name=='binary_rhs':bad['binary_outer_rows'][0]['rhs']='-1000'
        elif name=='point_derivative':bad['trigonometric_justification']['midpoint_evaluation']['derivative']=['0','0']
        else:bad['exact_rows'].pop()
        assert not p.verify('sin',1,0,-1,bounds,bad);mutation.append(name)
    assert not p.verify('sin',1,0,-1,[(F(-1,2),F(2,5)),(-2,2)],cert)
    assert p.verify('sin',1,0,-1,bounds,json.loads(json.dumps(cert)))
    invalid=[]
    calls=[lambda:p.relax('*',2,0,1,[(1,0),(0,1),(0,1)]),
           lambda:p.relax('sin',1,0,-1,[(float('nan'),1),(0,1)]),
           lambda:p.relax('sin',1,0,-1,[(0,float('inf')),(0,1)]),
           lambda:p.relax('sin',True,0,-1,[(0,1),(0,1)]),
           lambda:p.relax('sqrt',1,0,0,[(0,1),(0,1)]),
           lambda:p.relax('sin',1,0,-1.0,[(0,1),(0,1)]),
           lambda:p.relax('sin',1,0,-1,[(0,1),(0,1)],bits=63),
           lambda:p.binary_outer(p._row(((0,F(2)**20000),),0,'overflow'),[(0,1)])]
    for i,call in enumerate(calls):
        try:call()
        except (ValueError,TypeError,ArithmeticError):invalid.append(i)
        else:raise AssertionError('Invalid primitive input accepted')
    report=dict(status='PASS',source_hashes=p.sources(),algebraic_identities=algebra,
        rigorous_point_crosschecks=references,trigonometric_rules=trig,
        binary_rounding_proofs=rounding,canonical_certificates=certificates,
        tampering_rejected=mutation,caller_bound_change_rejected=True,serialized_replay_passed=True,
        invalid_inputs_rejected=len(invalid),seconds=time.perf_counter()-started,
        guarantee_basis='Exact identities, analytic Taylor/curvature bounds, directed arithmetic and exact row regeneration',
        random_coverage_used_as_guarantee=False,LP_infeasibility_proved=False)
    path=Path(__file__).with_suffix('.json');path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',algebraic_groups=len(algebra),rigorous_trig_points=len(references),
        canonical_certificates=len(certificates),tamper_controls=len(mutation),invalid_controls=len(invalid),seconds=report['seconds'])))


if __name__=='__main__':main()
