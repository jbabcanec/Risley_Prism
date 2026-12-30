"""Exact finite-value budget for the full twelve-coordinate R5 shape inverse.

Depends on the continuum theorems T and U, and F's explicit angular inverse.
Checks analytic majorants and composes error inequalities, not synthetic data.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial
from pathlib import Path
import json
import sympy as sp


@lru_cache(None)
def moment(j, rho):
    x = sp.Symbol("x")
    expression = 1/(1-x)
    for _ in range(j):
        expression = x*sp.diff(expression, x)
    return Q(expression.subs(x, sp.Rational(1, rho)))


def tail(N, j, rho):
    return Q(1, rho**(N+1))*sum(Q(comb(j, k)*(N+1)**(j-k))*moment(k, rho)
                               for k in range(j+1))


def univariate(N, j, rho, radius, magnitude, value_error):
    divisor = factorial(j)*radius**j
    gain = Q(2, divisor)*sum(k**j for k in range(N+1))
    remainder = Q(4*magnitude, divisor)*(tail(N, j, rho)+N**j*tail(N, 0, rho))
    return gain*value_error+remainder


def bivariate(N, j, k, rho, radius, magnitude, value_error):
    divisor = factorial(j)*factorial(k)*radius**(j+k)
    gain = Q(4, divisor)*sum(m**j for m in range(N+1))*sum(n**k for n in range(N+1))
    tj, tk, t0 = tail(N, j, rho), tail(N, k, rho), tail(N, 0, rho)
    mj, mk, m0 = moment(j, rho), moment(k, rho), moment(0, rho)
    outside = tj*mk+(mj-tj)*tk
    alias = N**(j+k)*(2*t0*m0-t0*t0)
    remainder = Q(8*magnitude, divisor)*(outside+alias)
    return gain*value_error+remainder


def majorants():
    # Real upstream states with just one active tilt |u| <= .005.
    sigma, m, b = Q(1, 50), Q(1551, 10**6), Q(21, 1000)
    assert Q(31, 20000)**2 < 1-Q(499999, 500000)**2
    assert Q(31, 20000)/Q(499999, 500000) < m
    assert 1-b*b > Q(9997, 10000)**2
    assert Q(7, 5)-Q(9997, 10000) < Q(401, 1000)
    assert sigma+m*Q(401, 1000) < Q(20623, 10**6)
    assert Q(20623, 10**6)**2 < Q(207, 10000)**2*(1-Q(20623, 10**6)**2)
    tmax = Q(207, 10000)
    assert Q(7, 5)**2+(Q(7, 5)**2-1)*tmax*tmax < Q(1401, 1000)**2
    assert (1+m*tmax)/(1-m*Q(17, 1000)) < Q(50003, 50000)
    pos = Q(1121, 1000)
    for _ in range(2):
        pos = Q(50003, 50000)*(pos+Q(51, 1000))+15*tmax
    assert pos+Q(51, 1000) < Q(1896, 1000)
    assert tmax+Q(1896, 1000)/50 < Q(61, 1000)
    # Holomorphic single-upstream-active functions on |u| <= 1/20.
    s, w, m, b = Q(31, 2000), Q(999, 1000), Q(2, 125), Q(1, 25)
    assert 1-s*s > w*w and s/w < m
    v = Q(999, 1000)
    assert 1-b*b > v*v
    assert Q(1, 50)+m*(Q(2, 5)+b*b/(1+v)) < b
    assert m*b/v < Q(1, 2)
    assert b/v < Q(41, 1000)
    assert Q(13, 10)**2-b*b > Q(1299, 1000)**2
    assert b/Q(1299, 1000) < Q(31, 1000)
    assert (1+m*Q(41, 1000))/(1-m*Q(17, 1000)) < Q(1001, 1000)
    pos = Q(1121, 1000)
    for _ in range(2):
        pos = Q(1001, 1000)*(pos+Q(93, 1000))+15*Q(41, 1000)
    assert pos < 3  # Use 10 for both position and angle to simplify budgets.
    assert Q(1, 200)*Q(101, 20) < Q(1, 20)  # rho=10 ellipse.
    assert Q(1, 100)*Q(5, 3) < Q(1, 20)  # rho=3 order ellipse.
    # tau at the last prism: pairwise |Delta tau| < delta when
    # |Delta n|,|Delta T| <= delta at the physical endpoints.
    assert Q(7, 5)**2/Q(13, 10)**3+Q(7, 5)*Q(21, 1000)*(1+Q(21, 1000)**2)/Q(13, 10)**3 < 1
    return {"upstream_P2_bound": str(pos), "all_exact_inequalities": True}


def budget(a0=Q(1, 10), target=Q(1, 1000), epsilon=Q(1, 10**45),
           order_degree=64, last_degree=112, upstream_degree=32):
    order_jets = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (1, 2), (2, 1))
    Eorder = max(bivariate(order_degree, i, j, 3, Q(1, 100), 800, epsilon)
                 for i, j in order_jets)
    order_allowance = Q(65000, 48*50**5)*a0**8
    assert Eorder < order_allowance
    Elast = max(univariate(last_degree, j, 3, Q(1), 150, epsilon)
                for j in (0, 1, 2, 3, 5))
    assert Elast <= a0**3/1000
    delta = 23000*Elast/(Q(9, 10)*a0)**5
    # h=arctan(T) errors <= delta; P2=Q3-3*tau3 errors <=4*delta.
    h = Q(1, 200)
    e1 = univariate(upstream_degree, 1, 10, h, 10, delta)
    e3 = univariate(upstream_degree, 3, 10, h, 10, delta)
    eP0 = univariate(upstream_degree, 0, 10, h, 10, 4*delta)
    eP1 = univariate(upstream_degree, 1, 10, h, 10, 4*delta)
    assert e1 <= a0/20
    # This forces the competitors' two upstream wedges to have the same
    # signs and magnitude >=a0/2, without assuming that floor beforehand.
    amin, amax = a0/2, Q(31, 100)
    fmin, fmax, tmax = Q(3, 10), Q(401, 1000), Q(21, 1000)
    nmin, nmax = Q(13, 10), Q(7, 5)
    assert (fmin-Q(1, 20))/fmax > Q(1, 2)
    cmin = amin*fmin
    C1 = amax*fmax
    C3 = amax**3*fmax*(1+(fmax+1)*(fmax+2)*(1+3*tmax*tmax))/6
    eT = delta
    eR = 6*e3/cmin**3+18*C3*e1/cmin**4
    eH = 6*tmax*eT
    eF = fmax**2/3*(eR+(1+3/fmin+2/fmin**2)*eH)
    eA = e1/fmin+C1*eF/fmin**2
    en = (fmax+1)*eF/nmin+tmax*fmax*(fmax+2)*eT/nmin
    etau = nmax*nmax/nmin**3*eT+nmax*tmax*(1+tmax*tmax)/nmin**3*en
    taumax, p0max, p1max, gmax = Q(17, 1000), Q(10), Q(200), Q(15)
    eD = (1+tmax*tmax)*eF+(2*tmax*(fmax+1)+taumax)*eT+tmax*etau
    eU = eP1/amin+p1max*eA/amin**2+(taumax+tmax)*eP0+p0max*(etau+eT)
    eg = (eU+gmax*eD)/fmin
    ep = eP0+2*tmax*eg+(6+2*gmax)*eT+6*etau
    native = max(delta, 60*delta, 64*eA, en, eg, ep)
    assert native < target
    states = 3*(order_degree+1)**2+6*(upstream_degree+1)*(last_degree+1)
    values = {"order_jet_error": Eorder, "order_jet_allowance": order_allowance,
              "last_coefficient_error": Elast, "last_native_error": delta,
              "upstream_first_angular_coefficient_error": e1,
              "upstream_third_angular_coefficient_error": e3,
              "upstream_wedge_degree_error": 64*eA, "upstream_glass_error": en,
              "gap_error": eg, "source_position_error": ep, "full_native_shape_error": native}
    return {"truth_wedge_sine_floor": str(a0), "target": str(target),
            "pairwise_normalized_value_error": str(epsilon),
            "degrees": {"order": order_degree, "last": last_degree, "upstream": upstream_degree},
            "state_count_upper_before_merging_duplicates": states,
            "bounds": {k: str(v) for k, v in values.items()},
            "approximate_display_only": {k: float(v) for k, v in values.items()}}


def main():
    guards = majorants()
    result = {"status": "PROVED_BUDGET_GIVEN_T_U_F", "majorants": guards,
              "finite_design": budget(),
              "scope": "All twelve normalized R5 shape coordinates and physical order; not speeds/phases or raw K=200",
              "prerequisites": ["T_scale_invariant_inverse.py", "U_three_prism_order.py", "F_upstream_inverse.md"]}
    path = Path("experiments/results/p3_broad_2026_09_29/constructive_shape_budget.json")
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "state_count_upper": result["finite_design"]["state_count_upper_before_merging_duplicates"],
                      "bounds_display_only": result["finite_design"]["approximate_display_only"]}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
