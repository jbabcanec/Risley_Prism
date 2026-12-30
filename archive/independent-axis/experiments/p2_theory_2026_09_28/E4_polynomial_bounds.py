"""Exact degree and integer coefficient bounds for the E4 physical graph.

The variables remain formal indeterminates. This creates no optical
observation, evaluates no physical parameter tuple, and runs no inverse.
"""
import sympy as s

A,n,d,sigma,Q,B,w,R,X=s.symbols('A n d sigma Q B w R X')
variables=(A,n,d,sigma,Q,B,w,R,X)
maximum_degree=0
maximum_norm=0
for j in range(33):
    u=s.Rational(j,128)
    q=sigma*w+B*A*u
    b=q*w-R*A*u
    v=R*w+q*A*u
    H=B*w-sigma*A*u
    polynomials=(B*B+sigma*sigma-n*n,
                 w*w+A*A*u*u-1,
                 R*R+q*q-1,
                 v*H*X-d*b*H-Q*B*R,
                 w-s.Rational(9,10),R-s.Rational(1,2),
                 v-s.Rational(1,2),H-1)
    for expression in polynomials:
        p=s.Poly(expression,*variables)
        denominator=s.ilcm(*(c.q for c in p.all_coeffs())) if p.is_univariate else s.ilcm(*(c.q for c in p.coeffs()))
        p=s.Poly(denominator*expression,*variables)
        assert all(c.q==1 for c in p.coeffs())
        degree=p.total_degree();norm=sum(abs(c) for c in p.coeffs())
        maximum_degree=max(maximum_degree,degree)
        maximum_norm=max(maximum_norm,norm)
        assert degree<=6 and norm<=2**26

assert 2*(5+1+33*3)+1==211
assert 2*(13+33*11)+1+2*33+2+10==831<1024
print('Physical graph: total degree <=',maximum_degree)
print('Cleared integer polynomial norm <=',maximum_norm,'< 2^26')
print('Pair comparison: 211 variables, at most 831 sign polynomials.')
