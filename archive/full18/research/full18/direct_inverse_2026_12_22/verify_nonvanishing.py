"""Rational replay of the angular-column theorem in Nonvanishing.md.

Run with python -B research/full18/direct_inverse_2026_12_22/verify_nonvanishing.py
from the project root. No numerical optimization or sample rays are used.
"""
from fractions import Fraction as F


def require(truth, step):
    if not truth:
        raise ArithmeticError(step)


def constants():
    u, nmax = F(".325"), F("1.55")
    m = tuple(map(F, (".05", ".238", ".445", ".6935")))
    z = tuple(map(F, (".998", ".971", ".895", ".720")))
    k = tuple(F(c) * (nmax - 1) for c in ("1.051", "1.157", "1.390"))
    p = tuple(map(F, ("7.4", "11.9", "21.7")))
    face = tuple(map(F, ("7.7", "13.8", "27.7")))
    lo = tuple(map(F, ("0", "-.95", "-4.84")))
    hi = tuple(map(F, ("5.5", "7.47", "12")))
    s = tuple(map(F, (".893", ".750", ".494")))
    eta = tuple(map(F, ("0", ".974", ".817")))
    gamma = tuple(map(F, (".332", ".511", ".707")))
    local = tuple(map(F, ("-2.3", "-9.3", "0")))
    # tan(18 deg)^2 = 1-2/sqrt(5). Beam slopes use pi < 22/7.
    t = F(22, 630)
    require(5*(1-u*u)**2 < 4 and 2*(t/(1-t*t/2))**2 < m[0]**2, "angles")
    require((p[0]-6*m[0]/z[0])**2 > 50 and p[0] > 6*m[0]/z[0], "entrance")
    for a, b in zip(m, z):
        require(a*a+b*b < 1, "unit air direction")

    for j in range(3):
        # Same incidence comparison as window_inverse_2026_12_22/extent.md.
        c = k[j]/(nmax-1)
        for n in (1, nmax):
            rhs = (n+1+(1+u*u)*c*c*(n-1))/(2*c) + u*m[j]
            require(rhs > 0 and n*n-m[j]**2 > rhs*rhs, "incidence")
        require(m[j]+u*k[j] < m[j+1] and z[j] > k[j], "kick")
        require(z[j+1]-u*m[j+1] > s[j] > 0, "outgoing normal")

        w, v = m[j]/z[j], m[j+1]/z[j+1]
        den = 1-u*w
        require(den > 0, "glass denominator")
        require((3-u*p[j])/den > lo[j] and lo[j] <= 0, "lower glass length")
        require((3+u*p[j])/den < hi[j], "upper glass length")
        require(p[j]+max(-lo[j], hi[j])*w < face[j], "exit position")
        if j < 2:
            require(v > w and p[j]+18*v-lo[j]*(w+v) < p[j+1], "air length >= 0")
            require(face[j]+(u*face[j]-F(".5"))*v < p[j+1], "air length < 0")

        acc = 1-k[j]*w*w/(4*s[j])
        require(acc > 0 and acc**2 > eta[j], "momentum transport")
        coeff_sq = min(((1+u*u)*m[j]/(s[j]*(z[j]-u*m[j])))**2,
                       (1+u*u)/(4*den*den))
        require(u*u+coeff_sq < gamma[j]**2, "local correction")
        arm = (F(".5") if j < 2 else 20)-gamma[j]*face[j]
        require(arm > 0 if j == 2 else arm/z[j+1]**3 > local[j], "local dot product")

    # Final incoming column. The combined glass and air expression is
    # piecewise affine in local glass length with a single join at zero.
    last = F("15.9")
    for length in (lo[2], 0, hi[2]):
        glass = length/z[2]**3 if length < 0 else F(length)/nmax
        require(23 > length and glass+(23-length)*eta[2] > last, "final transfer")
    require(last+(F("3.5")-hi[1])/z[2]**3 > 0, "second air plus final sign")
    second = lo[1]/z[1]**3 + (last+(F("3.5")-hi[1])/z[2]**3)*eta[1]
    require(second > 9, "second and final transfers")
    require(local[0]+9 > 0 and local[1]+last > 0, "screen column")
    return True


if __name__ == "__main__":
    constants()
    print("PASS: all three angular columns have a strictly positive pairing.")
