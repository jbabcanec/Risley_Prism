"""Exact local identities for eliminating a prism's internal glass direction.

These are symbolic constraints and rational prior consequences, not a solver.
The construction retains every physical parameter. See PRISM_ELIMINATION.md.
"""
from fractions import Fraction as F

from .algebraic_graph import Polynomial, Constraint


B_LOWER = F(4, 5)
B_UPPER = F(181, 100)
C_LOWER_ELEMENTARY = F(207, 1043)
C_UPPER_ELEMENTARY = F(181, 100)
C_LOWER = F(24, 85)
C_UPPER = F(151, 100)
D_LOWER = F(7, 15)


def direction_constraints(x, u, t, B, n, Q, V, secondary, *, C=None,
                          prefix='prism', strict=True):
    """Return the exact compressed direction relations and branch guards.

    Inputs are Polynomial expressions. Incoming (x,z) must be unit/forward in
    the surrounding graph. Rotor constraints supply Q^2+V^2=1+a^2. The native
    prior supplies n>1. If strict=False the exit-root/forward guards are closed
    only as an outer enlargement, not an equivalence to the strict trace.
    """
    x, u, t, B, n, Q, V, secondary = map(Polynomial.cast,
                                        (x, u, t, B, n, Q, V, secondary))
    contrast = B-t if C is None else Polynomial.cast(C)
    result = [Constraint(prefix+':glass_energy', B*B+x*x-n*n, 'eq'),
              Constraint(prefix+':face_Q', Q*Q-1-secondary*secondary, 'eq'),
              Constraint(prefix+':air_unit', u*u+t*t-1, 'eq'),
              Constraint(prefix+':tangential', Q*(u-x)-V*contrast, 'eq')]
    if C is not None:
        result.append(Constraint(prefix+':contrast', contrast-B+t, 'eq'))
    relation = 'gt' if strict else 'ge'
    result.extend(Constraint(prefix+suffix, expression, relation)
                  for suffix, expression in ((':positive_B', B), (':positive_Q', Q),
                                             (':forward', t), (':exit_root', Q*t-V*u)))
    return tuple(result)


def shared_normal_constraints(x, u, t, B, Q, V, D, E, rho, *, prefix='prism'):
    """Quadratic redundant constraints sharing rho=(1+a^2)(n^2-1).

    The caller defines global rho once per ordered physical prism using exact
    degree-two auxiliary equations. D and E are local unnormalized normal
    components. The three equations are consequences of direction_constraints.
    """
    x, u, t, B, Q, V, D, E, rho = map(Polynomial.cast, (x,u,t,B,Q,V,D,E,rho))
    return (Constraint(prefix+':incoming_normal', D-Q*B+V*x, 'eq'),
            Constraint(prefix+':outgoing_normal', E-Q*t+V*u, 'eq'),
            Constraint(prefix+':shared_normal_contrast', D*D-E*E-rho, 'eq'))


def symbolic_identity_residuals():
    """Free-polynomial identities; every returned polynomial is identically 0.

    The ideal-membership identities explicitly display the assumptions needed
    for the normal-contrast and positive-gain consequences. No physical input
    or numerical forward evaluation is used.
    """
    x,u,t,B,n,Q,V,P,L,d,Pe,Pn = [Polynomial.variable(i) for i in range(12)]
    R2 = Q*Q+V*V
    D, E = Q*B-V*x, Q*t-V*u
    Tin, Tout = Q*x+V*B, Q*u+V*t
    glass, air = B*B+x*x-n*n, u*u+t*t-1
    tangent = Q*(u-x)-V*(B-t)
    return {
        'glass_normal_tangent_norm': D*D+Tin*Tin-R2*(B*B+x*x),
        'air_normal_tangent_norm': E*E+Tout*Tout-R2*(u*u+t*t),
        'shared_normal_contrast_ideal': D*D-E*E-R2*(n*n-1)
            -R2*(glass-air)-tangent*(Tin+Tout),
        'normal_difference_ideal': Q*(D-E)-R2*(B-t)-V*tangent,
        'positive_gain_factorization_ideal': (B-t)*(Q*(B+t)-V*(u+x))
            -Q*(n*n-1)-Q*(glass-air)-(u+x)*tangent,
        # Exact elimination of the tilted-face position Pe from two lines.
        'flat_transfer_elimination_ideal':
            Q*(t*D*Pn-E*(B*P+d*x)-L*u*D)
            -D*(Q*t*Pn-E*Pe-Q*L*u)-E*(D*Pe-Q*(B*P+d*x)),
    }


def exact_controls():
    """Tiny deterministic exact algebra controls; no inverse/forward fixture."""
    residuals = symbolic_identity_residuals()
    if any(poly.terms for poly in residuals.values()):
        raise AssertionError('Nonzero symbolic prism identity')
    # Sign-negative control: the contrast equality requires its branch guards.
    # At V=0,Q=1,x=0,n=3/2,B=3/2 the reflected t=-1,u=0 obeys
    # energy/tangential equalities but violates both t>0 and Q*t-V*u>0.
    reflected = {'x': F(0), 'u': F(0), 't': F(-1), 'B': F(3,2),
                 'n': F(3,2), 'Q': F(1), 'V': F(0)}
    assert reflected['B']**2+reflected['x']**2 == reflected['n']**2
    assert reflected['u']**2+reflected['t']**2 == 1
    assert reflected['Q']*(reflected['u']-reflected['x']) == reflected['V']*(reflected['B']-reflected['t'])
    assert reflected['t'] < 0 and reflected['Q']*reflected['t']-reflected['V']*reflected['u'] < 0
    # Even a forward outgoing unit ray can be on the wrong square-root branch.
    # Choose output (40/41,9/41), V/Q=1/4 and glass direction ratio (5/13,12/13).
    n = F(2197, 1312)
    x, B, u, t, V, Q = n*F(5,13), n*F(12,13), F(40,41), F(9,41), F(1,4), F(1)
    assert F(13,10) < n < F(9,5)
    assert x*x+B*B == n*n and u*u+t*t == 1 and t > 0
    assert Q*(u-x) == V*(B-t)
    assert Q*t-V*u == -F(1,41)
    assert F(13,10)**2-1 > B_LOWER**2
    assert F(69,100)/F(1043,300) == C_LOWER_ELEMENTARY
    assert F(16,17)*F(3,10) == C_LOWER
    assert F(181,100)**2-1 < C_UPPER**2
    assert B_LOWER-F(1,3) == D_LOWER
    assert C_LOWER_ELEMENTARY < C_LOWER < C_UPPER < C_UPPER_ELEMENTARY
    return {'polynomial_identities': len(residuals),
            'identities': list(residuals), 'reflected_branch_negative_control': True,
            'forward_wrong_root_negative_control': True,
            'rational_bound_controls': 6, 'uses_numeric_forward_model': False}
