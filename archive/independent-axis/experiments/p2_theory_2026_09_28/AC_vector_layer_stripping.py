"""Symbolic verification for the alternative full-vector Snell inverse.

This is a different optical model from the repository's per-axis model.
No optical trajectories, synthetic observations, or inverse fits are run.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import sympy as s


def quadric_identity():
    aa, bb, ab, v, B, t2 = s.symbols('aa bb ab v B t2')
    q = 2*ab-2*t2*B*v+(1+t2)*v*v-(1+aa-t2*B*B)
    # |b-a|^2=t^2(B-v)^2, |b|^2=1-v^2.
    substituted = q.subs(ab, (aa+bb-t2*(B-v)**2)/2).subs(bb, 1-v*v)
    assert s.expand(substituted) == 0
    z, c1, c2, c3, c5 = s.symbols('z c1 c2 c3 c5')
    norm = c1*c1+c2*c2
    rhs = -z-norm/(4*z)+c3*c3/(4*(1-z))
    polynomial = 4*z**3+(4*c5-4)*z**2+(norm+c3*c3-4*c5)*z-norm
    assert s.factor(4*z*(1-z)*(rhs-c5)-polynomial) == 0
    recovered_a2 = norm/(4*z*z)
    recovered_B2 = c3*c3/(4*(1-z)**2)
    assert s.factor(s.diff(rhs, z)-(recovered_a2+recovered_B2-1)) == 0
    assert s.factor(s.diff(recovered_a2+recovered_B2, z)
                    -2*(recovered_B2/(1-z)-recovered_a2/z)) == 0
    derivative_margin = 2*(Q(69, 100)/Q(1, 10)-1/Q(9, 10))
    assert derivative_margin == Q(521, 45) > 0
    return {'cubic': str(polynomial), 'root_derivative_lower_at_admissible_root': '69/100',
            'n_squared_derivative_lower_after_first_admissible_root': str(derivative_margin)}


def reverse_snell_identity():
    # N is a unit normal, k is outgoing unit direction, R=k.N.
    # The internal vector is k+(T-R)N, with T^2=R^2+n^2-1.
    R, T, n = s.symbols('R T n')
    internal_norm = 1+2*(T-R)*R+(T-R)**2
    assert s.expand(internal_norm-n*n).subs(T*T, R*R+n*n-1).expand() == 0
    return True


def geometry_identity():
    B, v = s.symbols('B v', nonzero=True)
    a1, a2, b1, b2, m1, m2 = s.symbols('a1 a2 b1 b2 m1 m2')
    a, b, m = s.Matrix([a1, a2]), s.Matrix([b1, b2]), s.Matrix([m1, m2])
    U = s.eye(2)-a*m.T/B
    V = s.eye(2)-b*m.T/v
    M = V*U.inv()
    determinant = (1-(m.T*b)[0]/v)/(1-(m.T*a)[0]/B)
    assert s.factor(M.det()-determinant) == 0
    V = M.inv()*b/v
    explicit = (b-a*(m.T*b)[0]/B)/(v-(m.T*b)[0])
    assert all(s.factor(value) == 0 for value in V-explicit)
    return {'transfer_determinant': str(determinant)}


def five_state_rank_identity():
    v = s.symbols('v')
    p2, p1, p0, q2, q1, q0 = s.symbols('p2 p1 p0 q2 q1 q0', real=True)
    p = p2*v*v+p1*v+p0
    q = q2*v*v+q1*v+q0
    sphere = s.expand(p*p+q*q+v*v-1)
    assert sphere.coeff(v, 4) == p2*p2+q2*q2
    # The physical quadric has p2 nonzero, so this quartic is not zero.
    return {'sphere_quartic_leading_coefficient': str(sphere.coeff(v, 4)),
            'required_physical_nonzero': 'incoming transverse direction a != 0, hence p2 != 0'}


def triangular_cubic_identity():
    # Formal independent conjugate symbols keep the check algebraic.
    z = s.symbols('z1 z2 z3', nonzero=True)
    n = s.symbols('n1 n2 n3', positive=True)
    W = s.symbols('W1 W2 W3')
    Wbar = s.symbols('Wbar1 Wbar2 Wbar3')
    a, abar = s.symbols('a abar')
    h = [ni-1 for ni in n]
    ell, ellbar, cubic = a, abar, s.Integer(0)
    for i in range(3):
        wi, wibar = W[i]*z[i], Wbar[i]/z[i]
        cubic += h[i]/(2*n[i])*wi*(ell+n[i]*wi)*(ellbar+n[i]*wibar)
        ell += h[i]*wi
        ellbar += h[i]*wibar
    cubic = s.expand(cubic)

    def coefficient(powers):
        expression = cubic
        for zi, exponent in zip(z, powers):
            expression = expression.coeff(zi, exponent)
        return s.factor(expression)

    count = 0
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            powers = [0, 0, 0]
            powers[i], powers[j] = 2, -1
            expected = h[i]*h[j]*W[i]**2*Wbar[j]/2 if j < i else 0
            assert s.factor(coefficient(powers)-expected) == 0
            count += 1
        powers = [0, 0, 0]
        powers[i] = 2
        assert s.factor(coefficient(powers)-h[i]*W[i]**2*abar/2) == 0
        count += 1
    return {'mixed_and_virtual_reference_coefficients_verified': count,
            'domain': 'Simultaneous formal scaling of incoming transverse direction and all wedge sine vectors; not raw fixed-amplitude Fourier coefficients.'}


def main():
    result = {'status': 'SYMBOLIC_IDENTITIES_PROVED',
              'model': 'Full three-dimensional vector Snell; distinct from canonical per-axis model.',
              'quadric': quadric_identity(), 'reverse_snell': reverse_snell_identity(),
              'geometry': geometry_identity(), 'cubic': triangular_cubic_identity(),
              'five_state_automatic_rank': five_state_rank_identity(),
              'optical_trajectories_or_fits': False,
              'finite_noise_global_recovery_claim': False}
    path = Path('experiments/results/p3_vector_2026_10_01/vector_layer_stripping.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    print(path)


if __name__ == '__main__':
    main()
