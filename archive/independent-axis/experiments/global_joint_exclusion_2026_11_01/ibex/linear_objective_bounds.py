"""Exact bounded-domain lower support for an arbitrary linear objective.

For A*x<=b and y>=0, c*x >= min_box (c+A^T*y)*x - y*b.
Numerical optimality and stationarity are unnecessary. Nonzero residual
coefficients are bounded over the original closed rational box.
"""
from fractions import Fraction as F
import linear_dual as dual


def certificate(rows,bounds,objective,weights):
    bounds=tuple(tuple(map(F,p)) for p in bounds);weights=tuple(map(F,weights))
    if len(weights)!=len(rows) or any(w<0 for w in weights):raise ValueError('Nonnegative row weights required')
    if any(a>b for a,b in bounds):raise ValueError('Reversed box')
    c={};rhs=F(0);active=[]
    for j,v in objective:
        if type(j) is not int or not 0<=j<len(bounds):raise ValueError('Invalid objective index')
        c[j]=c.get(j,F(0))+F(v)
    for i,(row,w) in enumerate(zip(rows,weights)):
        if not w:continue
        active.append((i,w));rhs+=w*F(row['rhs'])
        for j,v in row['coefficients']:
            if type(j) is not int or not 0<=j<len(bounds):raise ValueError('Invalid row index')
            c[j]=c.get(j,F(0))+w*F(v)
    minimum=sum((v*bounds[j][0 if v>=0 else 1] for j,v in c.items()),F(0))
    return dict(schema='exact_bounded_linear_objective_support.v1',objective=tuple(objective),
        lower=minimum-rhs,box_minimum=minimum,weighted_rhs=rhs,combined_coefficients=sorted((j,v) for j,v in c.items() if v),
        active_weights=active,rows_binding=dual.digest(rows),bounds_binding=dual.digest(bounds),
        numerical_optimality_assumed=False,stationarity_assumed=False)


def verify(rows,bounds,proof):
    try:
        weights=[F(0)]*len(rows);seen=set()
        for j,v in proof['active_weights']:
            if type(j) is not int or not 0<=j<len(rows) or j in seen:return False
            seen.add(j);weights[j]=F(v)
        return dual.digest(certificate(rows,bounds,proof['objective'],weights))==dual.digest(proof)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
