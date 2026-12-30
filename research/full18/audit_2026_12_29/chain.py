"""Chains of general wedges in null coordinates, with an explicit sign for every root.

A transverse vector v is stored as the pair (v_plus, v_minus) = (v_x + i v_y, v_x - i v_y),
and u.v = (u_plus v_minus + u_minus v_plus)/2. A face of a rotor at angle theta has slope
(sigma_plus zeta, sigma_minus / zeta) with zeta = exp(i theta). Angles may be complex.

REFERENCE is the setup x_0 of the proof note. All numbers are mpmath numbers.
"""
import mpmath as mp


def cx(pair):
    """Null components of a real 2-vector given as (x, y)."""
    x, y = mp.mpf(pair[0]), mp.mpf(pair[1])
    return (mp.mpc(x, y), mp.mpc(x, -y))


def dot(u, v):
    return (u[0] * v[1] + u[1] * v[0]) / 2


REFERENCE = dict(
    N=[mp.mpf("1.3"), mp.mpf("-1.9"), mp.mpf("0.7")],
    sa=[("0.020", "0.035"), ("-0.030", "0.015"), ("0.025", "-0.020")],
    sb=[("0.205", "0.080"), ("0.110", "-0.120"), ("0.150", "0.095")],
    n=[mp.mpf("1.475"), mp.mpf("1.525"), mp.mpf("1.500")],
    h=[mp.mpf(3), mp.mpf(3), mp.mpf(3)],
    gaps=[mp.mpf(8), mp.mpf(8)],
    d=mp.mpf(125),
    s0=("0.0175", "-0.0262"),
    b=("2", "-3"),
    L0=mp.mpf(6),
    s=mp.mpf(20),
)


def faces(chain, theta, m=None):
    """List of (vertex z, slope pair, index after) for the first m prisms, and the vertex list."""
    m = len(chain["n"]) if m is None else m
    out = []
    z = mp.mpf(0)
    for j in range(m):
        zeta = mp.exp(1j * theta[j])
        a, b = cx(chain["sa"][j]), cx(chain["sb"][j])
        out.append((z, (a[0] * zeta, a[1] / zeta), chain["n"][j]))
        out.append((z + chain["h"][j], (b[0] * zeta, b[1] / zeta), mp.mpf(1)))
        if j < m - 1:
            z = z + chain["h"][j] + chain["gaps"][j]
    return out


def launch(chain):
    s0 = cx(chain["s0"])
    norm = mp.sqrt(1 + dot(s0, s0))
    q = (s0[0] / norm, s0[1] / norm)
    return dict(x=cx(chain["b"]), z=-chain["L0"], q=q, Z=1 / norm)


def refract(state, face, na, sign):
    """Travel to the face and refract. sign = +1 takes the principal root, -1 the other."""
    c, s, nb = face
    x, z, q, Z = state["x"], state["z"], state["q"], state["Z"]
    r = (q[0] / Z, q[1] / Z)
    tau = (c - z + dot(s, x)) / (1 - dot(s, r))
    x = (x[0] + tau * r[0], x[1] + tau * r[1])
    z = z + tau
    P = Z - dot(s, q)
    D = 1 + s[0] * s[1]
    rad = P * P + D * (nb * nb - na * na)
    E = sign * mp.sqrt(rad)
    mu = (E - P) / D
    q = (q[0] - mu * s[0], q[1] - mu * s[1])
    return dict(x=x, z=z, q=q, Z=Z + mu, P=P, E=E, rad=rad, tau=tau)


def run(chain, theta, signs=None, m=None):
    """States after each face of the first m prisms (list of 2m dicts), starting from the launch."""
    fs = faces(chain, theta, m)
    signs = [1] * len(fs) if signs is None else signs
    st = launch(chain)
    out = []
    na = mp.mpf(1)
    for k, f in enumerate(fs):
        st = refract(st, f, na, signs[k])
        out.append(st)
        na = f[2]
    return out


def at_plane(state, zplane):
    """Transverse point (null pair) where the ray of this state crosses the plane z = zplane."""
    t = zplane - state["z"]
    return (state["x"][0] + t * state["q"][0] / state["Z"], state["x"][1] + t * state["q"][1] / state["Z"])


def screen_z(chain, m=None):
    """Axial coordinate of the screen of the chain cut after m prisms.

    For the full chain this is the real screen. For a shorter chain it is the plane of the
    entrance vertex of the next prism, as in Section 8 of the proof note.
    """
    full = len(chain["n"])
    m = full if m is None else m
    z = mp.mpf(0)
    for j in range(m):
        z = z + chain["h"][j]
        if j < m - 1:
            z = z + chain["gaps"][j]
    return z + (chain["d"] if m == full else chain["gaps"][m - 1])


def spot(chain, theta, signs=None, m=None):
    st = run(chain, theta, signs, m)[-1]
    return at_plane(st, screen_z(chain, m))


def physical(chain, theta, m=None):
    """Strict tests at real angles on the physical roots."""
    states = run(chain, theta, None, m)
    for st in states:
        for v in (st["P"], st["rad"], st["E"], st["Z"]):
            if abs(mp.im(v)) > mp.mpf(10) ** -30 or mp.re(v) <= 0:
                return False
    for k in range(1, len(states)):
        if mp.re(states[k]["tau"]) <= 0:
            return False
    return mp.re(screen_z(chain, m) - states[-1]["z"]) > 0
