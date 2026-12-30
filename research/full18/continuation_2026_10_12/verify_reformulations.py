"""Exact symbolic checks for the October 12 reformulations.

No optical recovery, synthetic optical record, or runtime benchmark is run.
These algebraic checks supplement, and do not replace, the proofs in the notes.
Run from the repository root with Python and SymPy installed.
"""
import sympy as sp


def zero(value):
    entries = list(value) if isinstance(value, sp.MatrixBase) else [value]
    assert all(sp.simplify(entry) == 0 for entry in entries)


def check_sagittal_lift():
    a, b, delta, d, alpha, G = sp.symbols("a b delta d alpha G")
    A = a - delta * d
    E = A**2 - (G - alpha) * b**2
    lifted = delta**2 * d**2 - 2*a*delta*d - b**2*G + a**2 + alpha*b**2
    zero(E - lifted)
    H, residual = sp.symbols("H residual")
    zero((A**2 - H**2*b**2) - (A + H*b)*(A - H*b))
    zero((residual*(2*A-residual)).subs(residual, A+H*b) - (A**2-H**2*b**2))
    # Squaring alone does not retain the positive-H branch.
    assert 1**2 - 1*1**2 == 0 and 1 + 1*1 != 0
    print("PASS: sagittal lift, noise-factor identity, and lost-sign counterexample")


def check_projected_residual():
    # Polynomial identity example with a nontrivial off-image left inverse.
    # This is an abstract map, not an optical test or a physical certificate.
    x, z = sp.symbols("x z")
    theta = sp.Matrix([x, z])
    F1 = sp.Matrix([x, z, x+z])
    F2 = sp.Matrix([x*x, x*z, z*z])
    F = sp.Matrix([x+x*x+x*z, z+x*z+z*z, x+z+x*x*z])
    s = sp.Matrix(sp.symbols("s0:3"))
    w = sp.Matrix(sp.symbols("w0:3"))
    A = sp.Matrix([s[0]+w[0]-s[0]**2, s[1]+w[1]-s[0]*s[1]])
    on_model = dict(zip(list(s)+list(w), list(F1)+list(F2)))
    zero(A.subs(on_model, simultaneous=True)-theta)
    As = A.jacobian(s).subs(on_model, simultaneous=True)
    Aw = A.jacobian(w).subs(on_model, simultaneous=True)
    W = As+Aw
    J = F.jacobian(theta)
    DT = -As*(F-F1).jacobian(theta)-Aw*(F-F2).jacobian(theta)
    zero(DT-(sp.eye(2)-W*J))
    center = {x: sp.Rational(1, 3), z: sp.Rational(1, 4)}
    W0, J0, DT0 = (v.subs(center) for v in (W, J, DT))
    P = (sp.eye(2)-DT0).inv()
    C = P*W0
    zero(C*J0-sp.eye(2))
    zero(sp.eye(2)-P+P*DT0)
    h = sp.Matrix(sp.symbols("h0:3"))
    y0 = F.subs(center)
    new_map = theta+C*(y0+h-F)
    zero(new_map.jacobian(theta).subs(center))
    zero(new_map.jacobian(h)-C)
    for component in new_map:
        zero(sp.hessian(component, h))
        for hi in h:
            for ti in theta:
                zero(sp.diff(component, hi, ti))
    print("PASS: off-image identity, chord tangent equivalence, exact left inverse")
    print("PASS: constant shared-data derivative and zero mixed/noise Hessians")


def check_geometry_structure():
    x, z, u, v = sp.symbols("x z u v")
    f = (x*x+x*z)*u + (z*z+x)*v + x*z
    zero(sp.hessian(f, (u, v)))
    print("PASS: pure affine-geometry Hessian block vanishes")


if __name__ == "__main__":
    check_sagittal_lift()
    check_projected_residual()
    check_geometry_structure()
    print("No finite optical-box bound or global recovery is asserted by these checks.")
