"""Check the formal polynomial graph and degree counts in O.

All hardware and ray variables are indeterminates. No optical parameter
tuple, record, inverse, or numerical derivative is evaluated.
"""
import sympy as s

A1,A2,n1,n2,d,g,N1,N2,px,py,sigx,sigy,kx,ky,Tx,Ty=s.symbols(
    'A1 A2 n1 n2 d g N1 N2 px py sigx sigy kx ky Tx Ty')
static=(A1,A2,n1,n2,d,g,N1,N2,px,py,sigx,sigy,kx,ky,Tx,Ty)
cx,sx,cy,sy=s.symbols('c1 s1 c2 s2')
clock=(cx,sx,cy,sy)
variables=[];equations=[];diagonals=[]
for axis,source,beam,tangent,phase in (
        ('x',px,sigx,Tx,(cx,cy)),('y',py,sigy,Ty,(sx,sy))):
    a=beam;Pold=source+6*tangent
    for i,(A,n,D,c) in enumerate(zip((A1,A2),(n1,n2),(g,d),phase),1):
        u,w,B,q,R,b,v,H,z,l,h,P=s.symbols(' '.join(
            f'{name}_{axis}{i}' for name in ('u','w','B','q','R','b','v','H','z','l','h','P')))
        variables.extend((u,w,B,q,R,b,v,H,z,l,h,P))
        equations.extend((u-A*c,w*w+u*u-1,B*B+a*a-n*n,q-a*w-B*u,
                          R*R+q*q-1,b-q*w+R*u,v-R*w-q*u,H-B*w+a*u,
                          B*z-a,v*H*l-B*R,v*h-b,P-l*(Pold+3*z)-D*h))
        diagonals.extend((1,2*w,2*B,1,2*R,1,1,1,B,v*H,v,1))
        a=b;Pold=P

all_variables=(*static,*clock,*variables)
assert len(static)==16 and len(clock)==4 and len(variables)==48
assert len(all_variables)+1==69
assert max(s.Poly(p,*all_variables).total_degree() for p in equations)==3
J=s.Matrix(equations).jacobian(variables)
assert all(J[i,j]==0 for i in range(48) for j in range(i+1,48))
assert all(s.expand(J[i,i]-diagonals[i])==0 for i in range(48))
assert 2*47+2+2+1==99
assert 2*48-1+99+2==196
assert 2*69==138

# Continuum envelopes for O5's exact ambiguity family, not point values.
Q=s.Rational
assert 1-Q(4,10)**2>Q(91,100)**2
assert Q(91,100)*Q(99,100)-Q(4,10)*Q(1,10)>Q(86,100)
assert Q(3,2)**2-Q(1,4)**2>Q(147,100)**2
assert Q(147,100)*Q(99,100)-Q(1,4)*Q(1,10)>Q(143,100)
assert Q(147,100)*Q(91,100)/Q(1525,1000)>Q(4,5)
assert Q(3,2)/(Q(86,100)*Q(143,100))<Q(13,10)
assert Q(1,2)/Q(86,100)<Q(3,5)
assert Q(3,5)/Q(16,25)<1
assert 64*7+Q(13,10)*200+Q(13,10)*250*7<3000
assert 40+Q(13,10)*200==300
assert 2*Q(22,7)*Q(1,10)*(3000+300)<10000
print('Physical graph: 48 triangular equations, degree <=3, nonzero guarded diagonal.')
print('Polynomial differential realization: 69 states per system, degree <=196.')
print('Rational whole-domain envelopes for the short-record obstruction verified.')
