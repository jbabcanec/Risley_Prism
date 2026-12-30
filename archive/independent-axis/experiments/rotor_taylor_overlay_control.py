"""Exact algebraic controls for the whole-interval temporal overlay.

These are arithmetic/encoding controls, not generated optical recovery cases.
No inverse optimizer, SMT solver, optical evaluator, or hidden truth is used.
"""
import json
from fractions import Fraction as F
from math import comb
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risley_lattice.rotor_taylor_overlay import (
    tail_bound, coefficient_enclosures, add_rotor_taylor_overlay, polynomial_range,
    _bernstein_weights,
)
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Constraint, Polynomial as P


def cmul(a,b):
    return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])


def cpow(a,n):
    result=(F(1),F(0))
    while n:
        if n%2:result=cmul(result,a)
        a=cmul(a,a);n//=2
    return result


def cayley(h):
    return ((1-h*h)/(1+h*h),2*h/(1+h*h))


def direct_coefficient(center,radius,k,j):
    """Independent binomial formula, not the implemented derivative recurrence."""
    if k==0:return (F(int(j==0)),F(0))
    d=1+center*center
    aa=(center/d,1/d)
    minus_b=(-center/d,1/d)
    total=[F(0),F(0)]
    for a in range(min(k,j)+1):
        b=j-a
        value=cmul(cpow(aa,a),cpow(minus_b,b))
        weight=comb(k,a)*comb(k+b-1,b)*radius**j
        total=[x+weight*y for x,y in zip(total,value)]
    return cmul(cpow(cayley(center),k),total)


def main():
    checks=0
    for degree in (1,2,5,18):
        coefficients=tuple(F((-1)**j,j+1) for j in range(degree+1))
        weights=_bernstein_weights(degree)
        bb=[sum((w*a for w,a in zip(row,coefficients)),F(0)) for row in weights]
        lower,upper=polynomial_range(coefficients)
        for t in (F(0),F(1,7),F(1,2),F(6,7),F(1)):
            power=sum((a*(2*t-1)**j for j,a in enumerate(coefficients)),F(0))
            bernstein=sum((b*comb(degree,i)*t**i*(1-t)**(degree-i) for i,b in enumerate(bb)),F(0))
            assert power==bernstein and lower<=power<=upper
            checks+=1
    # Independent exact polynomial coefficients, including both rotation signs.
    for center in (F(-3,8),F(0),F(2,7)):
        radius=F(1,256)
        for k,coeff,tail in coefficient_enclosures(center,radius,8,degree=6,bits=160):
            for j,pair in enumerate(coeff):
                exact=direct_coefficient(center,radius,k,j)
                for interval,value in zip(pair,exact):
                    assert interval.lower<=value<=interval.upper
                    checks+=1
            for z in (F(-1),F(-1,3),F(0),F(2,5),F(1)):
                exact=cpow(cayley(center+radius*z),k)
                for axis in (0,1):
                    midpoint=sum((pair[axis].midpoint*z**j for j,pair in enumerate(coeff)),F(0))
                    error=tail+sum((pair[axis].width/2 for pair in coeff),F(0))
                    assert abs(exact[axis]-midpoint)<=error
                    checks+=1
    # Last sample of a 200-point scan: certify endpoints, not floating residuals.
    last=list(coefficient_enclosures(F(-3,8),F(1,256),200,degree=18,bits=160))[-1]
    k,coeff,tail=last
    for z in (F(-1),F(0),F(1)):
        exact=cpow(cayley(F(-3,8)+F(1,256)*z),k)
        for axis in (0,1):
            midpoint=sum((pair[axis].midpoint*z**j for j,pair in enumerate(coeff)),F(0))
            error=tail+sum((pair[axis].width/2 for pair in coeff),F(0))
            assert abs(exact[axis]-midpoint)<=error
            checks+=1
    assert tail_bound(0,F(1,4),18)==0
    assert tail_bound(199,F(1,512),18)<tail_bound(199,F(1,256),18)
    assert tail_bound(199,F(1,256),18)<tail_bound(199,F(1,256),12)
    checks+=3
    # The overlay must preserve all physical equations and every output port.
    g=build_reduced_transfer_graph(4)
    original_eq=tuple(g.equalities);original_ub=tuple(g.inequalities)
    physical=tuple(g.variable_names[:18]);outputs=tuple(map(tuple,g.output_indices))
    bounds=dict(g.rational_bounds)
    for i in range(3):bounds[i]=(F(-1,100),F(1,100))
    result=add_rotor_taylor_overlay(g,bounds,degree=8)
    assert tuple(g.equalities[:len(original_eq)])==original_eq
    assert tuple(g.inequalities[:len(original_ub)])==original_ub
    assert tuple(g.variable_names[:18])==physical
    assert tuple(map(tuple,g.output_indices))==outputs
    assert result['added_variables']==24 and result['added_equalities']==24
    assert result['added_inequalities']==36
    assert len(result['bounds'])==len(g.variable_names)
    assert all(c.polynomial.degree<=2 for c in g.equalities+g.inequalities)
    checks+=8
    # Encode a rational rotor point and check the appended constraints exactly.
    for z in (F(-1),F(1,3),F(1)):
        values={}
        names={name:j for j,name in enumerate(g.variable_names)}
        for i in range(3):
            h=z/100;initial=(F(1,7),F(-1,13))
            values[names[f'h{i+1}']]=h
            for j in range(1,9):values[names[f'temporal_{i}_power_{j}']]=z**j
            for k in range(4):
                rotor=cmul(initial,cpow(cayley(h),k))
                values[names[f'U_{i}_{k}']],values[names[f'W_{i}_{k}']]=rotor
        def evaluate(poly):
            total=F(0)
            for monomial,a in poly.terms.items():
                for j in monomial:a*=values[j]
                total+=a
            return total
        for c in g.equalities[len(original_eq):]:
            assert evaluate(c.polynomial)==0;checks+=1
        for c in g.inequalities[len(original_ub):]:
            assert evaluate(c.polynomial)>=0;checks+=1
        for name,j in names.items():
            if name.startswith(('U_','W_')):
                lo,hi=result['bounds'][j]
                assert lo<=values[j]<=hi;checks+=1
    # An altered temporal recurrence is refused before graph mutation.
    bad=build_reduced_transfer_graph(2);box=dict(bad.rational_bounds)
    for i in range(3):box[i]=(F(-1,100),F(1,100))
    changed=next(i for i,c in enumerate(bad.equalities) if c.label=='U_0_1:value')
    old=bad.equalities[changed]
    bad.equalities[changed]=Constraint(old.label,old.polynomial+P.constant(1),'eq')
    before=(len(bad.variable_names),len(bad.equalities),len(bad.inequalities))
    try:add_rotor_taylor_overlay(bad,box,degree=8)
    except ValueError:pass
    else:raise AssertionError('Changed recurrence accepted')
    assert before==(len(bad.variable_names),len(bad.equalities),len(bad.inequalities))
    checks+=2
    clean=build_reduced_transfer_graph(2);box=dict(clean.rational_bounds)
    for i in range(3):box[i]=(F(-1,100),F(1,100))
    before=(len(clean.variable_names),len(clean.equalities),len(clean.inequalities))
    try:add_rotor_taylor_overlay(clean,box,degree=8,bits=8)
    except ValueError:pass
    else:raise AssertionError('Invalid precision accepted')
    assert before==(len(clean.variable_names),len(clean.equalities),len(clean.inequalities))
    checks+=2
    print(json.dumps(dict(status='PASS',exact_checks=checks,
        last_sample_complex_tail_upper=float(tail),
        full18_recovery_certified=False,optical_cases_generated=0,solver_calls=0)))


if __name__=='__main__':main()
