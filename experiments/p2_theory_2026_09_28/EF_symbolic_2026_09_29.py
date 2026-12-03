"""Exact identities only. No optical samples, solver, or fitted observations."""
import sympy as sp

s, n, A, D = sp.symbols('s n A D', positive=True)
F, T = sp.symbols('F T', positive=True)

# Formal normal-incidence series; s is an indeterminate, not an optical state.
w = sp.series(sp.sqrt(1-s*s), s, 0, 7).removeO()
R = sp.series(sp.sqrt(1-n*n*s*s), s, 0, 7).removeO()
t = sp.series(s*(n*w-R)/(R*w+n*s*s), s, 0, 7).removeO().expand()
c = [sp.factor(t.coeff(s, k)) for k in (1, 3, 5)]
print('normal tangent coefficients:', c)
features = sp.Matrix([D*A**k*ck for k, ck in zip((1,3,5), c)])
Jshape = features.jacobian((A,n,D))
print('shape determinant:', sp.factor(Jshape.det()))
J0shape = Jshape.subs({A:sp.Rational(1,5), n:sp.Rational(3,2), D:1})
B0 = sp.Matrix([[1,1], [sp.Rational(7,200),-sp.Rational(1,50)]])
# Rows per even block: c0,c2; columns: sigma,q. The c2 sigma coefficient
# is D*(n-1)*(3*n-1)*A**2/2 = 7/200 at the specified rational centre.
J0 = sp.diag(J0shape, B0, B0)
Jinv = J0.inv()
Jnorm = max(sum(abs(v) for v in Jinv.row(i)) for i in range(7))
print('seven-coordinate determinant:', sp.factor(J0.det()))
print('inverse infinity norm:', Jnorm)
print('local radius:', 1/(98*sp.Integer(80000)*Jnorm))
assert J0.det() == sp.Rational(121,640000000000)
assert Jnorm == 88738
t_sigma = sp.series(w/(R*(R*w+n*s*s)**2),s,0,4).removeO().expand()
assert sp.factor(t_sigma.coeff(s,0)-1) == 0
assert sp.factor(t_sigma.coeff(s,2)-(n-1)*(3*n-1)/2) == 0

# F: first/third angular coefficients and strictly decreasing invariant.
H = 1+3*T*T
ratio = (1+(F+1)*(F+2)*H)/F**2
assert sp.simplify(ratio-(H+3*H/F+(1+2*H)/F**2)) == 0
assert sp.simplify(sp.diff(ratio,F)+3*H/F**2+2*(1+2*H)/F**3) == 0

# Physical n relation verifies the angular third derivative at zero tilt.
n2 = ((F+1)**2+T*T)/(1+T*T)
third = (F+1)*(n2-1)*(1+3*T*T)*(1+T*T)
assert sp.factor(third-F*(F+1)*(F+2)*(1+3*T*T)) == 0

# E2: second position coefficient after eliminating the unknown Q.
d, X0 = sp.symbols('d X0', real=True)
tau = T/(F+1)
tm = (1+T*T)*F
tmm = (1+T*T)*T*F*(3*F+2)
ell2 = tau*(tau-T)-tm
H0 = 1+T*T+T*T/(F+1)**2
C = (1+T*T)*(3*F+4)/2+T*T/(F+1)**2
assert sp.factor(ell2+F*H0) == 0
assert sp.factor(d*tmm/2+(X0-d*T)*ell2-F*(d*T*C-X0*H0)) == 0
Fprime = F*(F+2)*T/((F+1)*(1+T*T))
derived = sp.diff(T*T/(F+1)**2,T)+sp.diff(T*T/(F+1)**2,F)*Fprime
assert sp.factor(derived-2*T*n2/(F+1)**4) == 0
margin = (sp.Rational(49,20)-sp.Rational(9,10)*sp.Rational(458,169))*sp.Rational(3,10)
assert margin == sp.Rational(111,33800)
assert sp.Rational(18,13)*(sp.Rational(55,16)+sp.Rational(63,40)) < 7
print('entering-ray derivative floor:', margin)

# Rational inequalities for the declared complex E box.
assert sp.Rational(3,25)*sp.Rational(21,20)+sp.Rational(1,20)+sp.Rational(17,50)*sp.Rational(21,100) < sp.Rational(1,4)
assert sp.Rational(21,1000)*sp.Rational(21,20)+sp.Rational(3,40)+sp.Rational(21,10000) < sp.Rational(1,10)
assert sp.Rational(101,100)*sp.Rational(4,5)+sp.Rational(1,100)*sp.Rational(5,3) < 1

# Prior trigonometric envelopes from exact alternating Taylor bounds.
pi_up = sp.Rational(22,7)
angle18, angle25 = pi_up/10, 5*pi_up/36
def sin_upper(x):
    return x-x**3/6+x**5/120
assert sin_upper(angle18) < sp.Rational(31,100)
assert sin_upper(angle25) < sp.Rational(423,1000)
assert sin_upper(angle25)/(1-angle25**2/2) < sp.Rational(1,2)
assert sp.Rational(423,1000)**2 < sp.Rational(35,100)**2*(sp.Rational(13,10)**2-sp.Rational(423,1000)**2)
assert sp.Rational(432,1000)**2 < sp.Rational(49,100)**2*(1-sp.Rational(432,1000)**2)
assert sp.Rational(432,1000)**2 < sp.Rational(36,100)**2*(sp.Rational(13,10)**2-sp.Rational(432,1000)**2)
assert (1+sp.Rational(32,10000)*sp.Rational(49,100))/(1-sp.Rational(32,10000)*sp.Rational(35,100)) < sp.Rational(1003,1000)
assert sp.Rational(1003,1000)*sp.Rational(181,20)+15*sp.Rational(49,100)+3*sp.Rational(36,100) < 18

# Exact interpolation weight bounds (coefficient rows of the inverse).
for degree in (3,5):
    V = sp.Matrix([[sp.Integer(j)**k for k in range(degree+1)]
                   for j in range(degree+1)])
    W = V.inv()
    norms = [sum(abs(v) for v in W.row(k)) for k in range(degree+1)]
    print('interpolation degree', degree, 'row norms:', norms)

# Two-prism resonant-grid construction is an integer identity.
q = sp.symbols('q', integer=True, positive=True)
assert sp.expand((2*q+1)*2*q+1-(4*q*q+2*q+1)) == 0

# Existing AUDIT_B.md q=9 witness: one exact finite lattice inequality.
residues=[]
for d1 in range(-18,19):
    for d2 in range(-18,19):
        if 0<abs(d1)+abs(d2)<=18:
            residue=(210*d1+11*d2)%2000
            residues.append(min(residue,2000-residue))
assert min(residues) == 11
print('existing q=9 separation witness:', sp.Rational(min(residues),100))

# K: the confluent determinant normalization, with formal nodes.
z1,z2,z3,fs = sp.symbols('z1 z2 z3 fs', nonzero=True)
nodes=[z1,z2,z3]
confluent=sp.Matrix([[z**k for z in nodes]+[sp.Rational(k,1)*z**k/fs for z in nodes] for k in range(6)])
expected=-sp.prod(nodes)*sp.prod((nodes[j]-nodes[i])**4 for i in range(3) for j in range(i+1,3))/fs**3
assert sp.factor(confluent.det(method='domain-ge')-expected)==0
print('confluent determinant identity verified for three formal nodes.')
print('Exact symbolic identities verified.')
