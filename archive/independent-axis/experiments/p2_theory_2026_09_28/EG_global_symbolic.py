"""Exact formal identities and rational inequalities for E3 and G2.

No optical state, observed record, forward model, or recovery solver is used.
"""
from fractions import Fraction as Q
import sympy as s

n,m,d,g,A,B=s.symbols('n m d g A B', positive=True)
x=A*(n-1);y=B*(m-1);H=d+g+3/m
L1=x*H;L2=y*d
C21=A*A*B*(n-1)**2*(m-1)*(d*m*(3*m+1)-2*(g*m+3))/(2*m*m)
C12=A*B*B*(n-1)*(m-1)*(d*m*(3*m-1)-2*(g*m+3))/(2*m)
z=s.symbols('z',positive=True)
P=-2*m*z*z+(3*m*m+3*m-2)*z-3*(m*m-1)
assert s.factor(L1*C12-L2*C21-x*x*y*y*d*d*P.subs(z,H/d)/(2*m*(m-1)))==0
assert s.factor(P-(m+1)-(z-1)*((m-1)*(3*m+2)-2*m*(z-1)))==0
assert Q(3,10)*Q(59,10)-2*Q(9,5)*Q(7,20)==Q(51,100)
assert Q(3,10)**4*50**2*Q(35,36)==Q(315,16)

S=n*n-n+1
R=(3*n**4-5*n**3+7*n*n-5*n+3)/(2*S*S)
assert s.factor(s.diff(R,n)+(n-1)*(n+1)*(n*n-3*n+1)/(2*S**3))==0
mu=Q(3,10)*Q(23,10)*Q(29,25)/(2*Q(61,25)**3)
assert mu==Q(50025,1815848)

# Native complex-disk estimates for the one-prism proof.
assert Q(423,1000)*Q(1013,1000)+Q(9,5)*Q(155,1000)<Q(708,1000)
assert 1-Q(708,1000)**2>Q(7,10)**2
assert 1+Q(708,1000)**2<Q(123,100)**2
assert Q(7,10)-Q(123,100)*Q(13,1000)-Q(708,1000)*Q(155,1000)>Q(57,100)
assert Q(708,1000)*Q(1013,1000)+Q(123,100)*Q(155,1000)<Q(91,100)
assert (Q(1013,1000)+Q(423,1000)*Q(155,1000)/Q(122,100))/(Q(7,10)*Q(57,100)**2)<5

# Two-prism bidisk proof, using only the declared rational envelopes.
assert Q(45,100)*Q(1001,1000)+Q(19,10)*Q(4,100)<Q(53,100)
assert Q(84,100)*Q(999,1000)-Q(53,100)*Q(4,100)>Q(8,10)
assert Q(58,100)*Q(1001,1000)+Q(19,10)*Q(4,100)<Q(66,100)
assert Q(75,100)*Q(999,1000)-Q(66,100)*Q(4,100)>Q(7,10)
assert Q(66,100)*Q(1001,1000)+Q(12,10)*Q(4,100)<Q(71,100)
assert Q(11,10)*Q(999,1000)-Q(58,100)*Q(4,100)>1
assert Q(19,10)*Q(12,10)/Q(7,10)<Q(33,10)
assert Q(123,100)*Q(11,10)/Q(75,100)<2
assert 2/Q(7,10)**3<6
assert Q(324,100)/Q(11,10)**3<Q(5,2)
assert Q(33,10)*(Q(1,2)+Q(3,2)+3+Q(3,5))<20
assert 3*6+20*10+3*3*Q(5,2)+15*4<320
assert Q(33,10)*320+2*(20*42+3*Q(33,10)*Q(5,2)+200*6)<6000

a0=Q(1,10);astar=3*a0/104
C1=2*16384;C2=16384**2;C3=16384**3
BT=4*C2/(147*astar**2)+Q(2,175)
BN=8486*BT+11
U=40*(C1+8*BN)+110*(C3+512*BN)
margin=min(Q(1),(15*a0/(2*C1))**2,(315*a0**4/(32*U))**2)
assert margin>Q(1,10**49)

# A candidate extension, not a positivity proof for its full geometry.
# The coordinate-corrected angular invariant cancels upstream curvature.
T,h=s.symbols('T h',real=True)
hp=h*(h+2)*T/((h+1)*(1+T*T))
def derivative(e):return s.diff(e,T)+s.diff(e,h)*hp
b=(1+T*T)*h;c=(1+T*T)*T*h*(3*h+2)/2
V=derivative(c)-b*derivative(derivative(b))/2-derivative(b)*c/b
Vexpected=h*(h+2)*(T*T*h*h+T*T*h+T*T+h*h+2*h+1)/(2*(h+1)**3)
assert s.factor(V-Vexpected)==0

# Position curvature when the first outgoing tangent is the coordinate.
f=s.symbols('f',positive=True)
S=1+T*T
aa=S*f;ac=S*T*f*(3*f+2)/2
ell1=-T*f/(f+1);ell2=-f*(S+T*T/(f+1)**2)
Pcurv=2*(ell2/aa**2-ell1*ac/aa**3)
assert s.factor(Pcurv-(-2+T*T*(f+2)*(f-1)/(f+1)**2)/(f*S*S))==0
n2=((h+1)**2+T*T)/S
tau=T/(h+1)
assert s.factor(derivative(tau)-n2/(h+1)**3)==0
assert s.factor(derivative(derivative(tau))+3*n2*(n2-1)*T/(h+1)**5)==0
bpp=h*(3*h+4)/(h+1)+T*T*h*(h+2)*(3*h*h+6*h+4)/((h+1)**3*S)
assert s.factor(derivative(derivative(b))-bpp)==0

# Coordinate covariance of the corrected orientation expression. These are
# formal jets, not optical observations or a numerical finite-difference test.
a,c,L1,L2,C20,C02,C11,C12,C21=s.symbols('a c L1 L2 C20 C02 C11 C12 C21')
def orient(l1,l2,c20,c02,c11,c12,c21):
    return (l1*c12-l2*c21)*l1*l2-c11*(l1*l1*c02-l2*l2*c20)
original=orient(L1,L2,C20,C02,C11,C12,C21)
transformed=orient(a*L1,L2,c*L1+a*a*C20,C02,a*C11,a*C12,c*C11+a*a*C21)
assert s.expand(transformed-a**3*original)==0

print('E3 monotone invariant and G2 orientation identity verified exactly.')
print('E3 index derivative floor:',mu)
print('G2 free-order separation for A_min=1/10 exceeds 10^-49.')
print('Uniform analytic estimates verified by rational inequalities.')
