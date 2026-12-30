"""Independent six-surface vector Snell trace for three rotating wedge prisms.

Written for the December 29, 2026 audit. It shares no code with the project
solvers. Every prism is a right-angle wedge with one face normal to the axis
and one tilted face. Its orientation is one letter:

    F  flat face first (toward the source), tilted face second
    T  tilted face first, flat face second

"FFF" is the model of the December 25 manuscript. The Thorlabs bench of
Section 6 has its two flat faces toward each other, which is "TF".

Parameter vector (same order as the Lean chart):
    N[3] signed Hz, alpha[3] wedge angle rad, phi[3] thick-side azimuth rad,
    n[3] index, d, g, beta_x, beta_y (launch tilts, rad), b_x, b_y.
Lengths share one unit. h is the axial vertex thickness of each prism, the
glass thickness at transverse point x is h + u.x with u = tan(alpha) e_phi
in both orientations, g is the on-axis air distance between successive prisms
and d the on-axis distance from the last vertex to the screen. The launch
offset b is reported on the plane L0 upstream of the first vertex.

The arithmetic is generic. Pass ops=MP for mpmath numbers (real or complex,
for complex-step derivatives) or ops=FL for Python floats.
"""
import math


class FL:
    sqrt = staticmethod(math.sqrt)
    sin = staticmethod(math.sin)
    cos = staticmethod(math.cos)
    tan = staticmethod(math.tan)
    pi = math.pi

    @staticmethod
    def re(x):
        return x


class _MP:
    def __getattr__(self, name):
        import mpmath
        if name == "re":
            return lambda x: mpmath.re(x)
        if name == "pi":
            return mpmath.pi
        return getattr(mpmath, name)


MP = _MP()


class Unphysical(ValueError):
    pass


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def surfaces(par, t, orient, h, ops, gaps=None):
    """Return the list of (vertex z, slope vector s, index after) and the screen z.

    A surface is the plane z = vertex + s.x. Its forward normal is (-s, 1).
    gaps=(g1, g2) replaces the common gap par[13] by two separate air gaps.
    """
    N, alpha, phi, n = par[0:3], par[3:6], par[6:9], par[9:12]
    d, g = par[12], par[13]
    gap = (g, g) if gaps is None else gaps
    out = []
    z = 0
    for j in range(3):
        theta = phi[j] + 2 * ops.pi * N[j] * t
        a = ops.tan(alpha[j])
        u = (a * ops.cos(theta), a * ops.sin(theta))
        if orient[j] == "F":
            out.append((z, (0, 0), n[j]))
            out.append((z + h[j], u, 1))
        elif orient[j] == "T":
            out.append((z, (-u[0], -u[1]), n[j]))
            out.append((z + h[j], (0, 0), 1))
        else:
            raise ValueError("orientation letters are F and T")
        z = z + h[j] + (gap[j] if j < 2 else d)
    return out, z


def trace_planes(surf, zscreen, s0, x0, L0, ops=FL, check=True, detail=None):
    """Trace one ray through a list of planes and return the screen point.

    surf is a list of (vertex z, slope vector s, index after the plane). The
    plane is z = vertex + s.x and its forward normal is (-s, 1). The ray starts
    at transverse point x0 on the plane z = -L0 with slope s0, in air.
    """
    norm = ops.sqrt(1 + _dot(s0, s0))
    q = (s0[0] / norm, s0[1] / norm)      # transverse optical momentum
    Z = 1 / norm                           # axial optical momentum
    x = (x0[0], x0[1])
    z = -L0
    na = 1
    first = True
    for vertex, s, nb in surf:
        # travel to the plane z = vertex + s.x
        r = (q[0] / Z, q[1] / Z)
        den = 1 - _dot(s, r)
        tau = (vertex + _dot(s, x) - z) / den
        if check and not first and not ops.re(tau) > 0:
            raise Unphysical("nonpositive travel")
        if check and not ops.re(den) > 0:
            raise Unphysical("grazing or backward incidence")
        first = False
        x = (x[0] + tau * r[0], x[1] + tau * r[1])
        z = z + tau
        # refraction: (q, Z) -> (q, Z) + mu (-s, 1), new length nb
        P = Z - _dot(s, q)
        D = 1 + _dot(s, s)
        rad = P * P + D * (nb * nb - na * na)
        if check and not ops.re(rad) > 0:
            raise Unphysical("total internal reflection")
        E = ops.sqrt(rad)
        mu = (nb * nb - na * na) / (P + E)
        q = (q[0] - mu * s[0], q[1] - mu * s[1])
        Z = Z + mu
        if check and not ops.re(Z) > 0:
            raise Unphysical("nonforward ray")
        if detail is not None:
            detail.append(dict(x=x, z=z, q=q, Z=Z, tau=tau, P=P, E=E))
        na = nb
    tau = zscreen - z
    if check and not ops.re(tau) > 0:
        raise Unphysical("screen behind the last face")
    return (x[0] + tau * q[0] / Z, x[1] + tau * q[1] / Z)


def spot(par, t, orient="FFF", h=(3, 3, 3), L0=6, ops=FL, check=True, detail=None, gaps=None):
    """Screen point (x, y) at time t. Raises Unphysical if a strict test fails."""
    surf, zscreen = surfaces(par, t, orient, h, ops, gaps)
    s0 = (ops.tan(par[14]), ops.tan(par[15]))
    return trace_planes(surf, zscreen, s0, (par[16], par[17]), L0, ops, check, detail)


def record(par, times, orient="FFF", h=(3, 3, 3), L0=6, ops=FL, check=True):
    """Flat list [x0, y0, x1, y1, ...] of screen coordinates."""
    out = []
    for t in times:
        p = spot(par, t, orient, h, L0, ops, check)
        out.extend(p)
    return out


def manuscript_stage(p, q, u, n, h, ell):
    """Equations (2)-(5) of the manuscript, transcribed literally (floats)."""
    H = math.sqrt(n * n - _dot(q, q))
    P = H - _dot(u, q)
    f = (h + _dot(u, p)) / P
    x = (p[0] + f * q[0], p[1] + f * q[1])
    D = 1 + _dot(u, u)
    E = math.sqrt(P * P - D * (n * n - 1))
    lam = (n * n - 1) / (P + E)
    Q = (q[0] + lam * u[0], q[1] + lam * u[1])
    Z = H - lam
    v = (Q[0] / Z, Q[1] / Z)
    w = ell - _dot(u, x)
    y = (x[0] + w * v[0], x[1] + w * v[1])
    tests = dict(H=H, P=P, E2=P * P - D * (n * n - 1), Z=Z, glass=h + _dot(u, p), air=w)
    return y, Q, tests


def manuscript_spot(par, t, h=(3, 3, 3), L0=6):
    """Three applications of Eqs. (1)-(5) in the FFF order."""
    N, alpha, phi, n = par[0:3], par[3:6], par[6:9], par[9:12]
    d, g = par[12], par[13]
    s0 = (math.tan(par[14]), math.tan(par[15]))
    p = (par[16] + L0 * s0[0], par[17] + L0 * s0[1])
    nrm = math.sqrt(1 + _dot(s0, s0))
    q = (s0[0] / nrm, s0[1] / nrm)
    for j in range(3):
        th = phi[j] + 2 * math.pi * N[j] * t
        a = math.tan(alpha[j])
        u = (a * math.cos(th), a * math.sin(th))
        p, q, _ = manuscript_stage(p, q, u, n[j], h[j], g if j < 2 else d)
    return p
