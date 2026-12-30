"""Independent rational jet, noise and finite-comparison audit; no optics."""
from fractions import Fraction as F
import hashlib
import json
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def multiply(a, b, degree=4):
    return [sum((a[k]*b[j-k] for k in range(j+1)), F(0)) for j in range(degree+1)]


def compose_derivative_bounds(outer, inner):
    # Positive exponential-series majorants, independently assembling the
    # repeated-chain-rule coefficients rather than copying the source list.
    power = [F(1), F(0), F(0), F(0), F(0)]
    increment = [F(0)] + [inner[j]/factorial(j) for j in range(1,5)]
    result = [F(0)]*5
    for k in range(5):
        for j in range(5):
            result[j] += outer[k]*power[j]/factorial(k)
        power = multiply(power, increment)
    return [result[j]*factorial(j) for j in range(5)]


def main():
    checks = []
    def check(name, condition, **detail):
        assert condition, name
        checks.append(dict(name=name, passed=True, **detail))

    # Independent, sharper all-state positional envelope after the previously
    # proved outgoing-sine caps 1/4,1/2,4/5. Signed legs are not assumed positive.
    p2 = F(15,3)
    e2 = (p2+F(3,4))/(1-F(1,12))
    p3 = e2*(1+F(2,9))+10
    e3 = (p3+F(3,2))/(1-F(1,6))
    screen = e3*(1+F(4,9))+F(800,3)
    check('Independent signed-position target envelope',
          e2 == F(69,11) and p3 == F(53,3) and e3 == 23 and screen == F(2699,9) < 300,
          target_coordinate_absolute_upper=str(screen))
    check('Final outgoing sine cap follows before position propagation',
          1-F(927,1000)**2 > F(3,8)**2 and
          F(927,1000)*F(483,500)-F(3,8)*F(13,50) < F(4,5))

    scalar = list(map(F, (7,1600,400,61000,130000)))
    effective = [F(1,100),F(13,20),F(43),F(2740),F(178000)]
    computed = compose_derivative_bounds(scalar, effective)
    advertised = list(map(F, (7,1040,69000,4500000,300000000)))
    check('Exponential-series chain-rule majorants fit every advertised path derivative',
          all(a <= b for a,b in zip(computed,advertised)), exact_bounds=list(map(str,computed)))
    residual_jet = [F(408)] + [advertised[j]/factorial(j) for j in range(1,5)]
    objective4 = 400*F(1,2)*factorial(4)*multiply(residual_jet,residual_jet)[4]
    check('Independent square-series objective fourth derivative',
          objective4 == 62161200000000 < 10**14, exact_bound=str(objective4))

    squares = sum((F(k,20)**2 for k in range(200)),F(0))
    rms_factor = 20*F(22,7)**2*82/90
    check('Per-axis RMS noise gives the advertised mixed-curvature envelope',
          squares == F(26467,4) < 82**2 and rms_factor == F(79376,441) < 180 < 219,
          sum_squared_times=str(squares), factor_per_K_eta=str(rms_factor))
    eta = F(1,100000)
    check('RMS coordinate errors are small enough for the residual envelope', 200*eta*eta < 1)
    check('Deterministic phase-pair gap survives either noise convention',
          F(9,32)-219*eta > F(27,100) and
          (F(27,100)**2-F(61,1000))*15**2 == F(1071,400) > 1)

    rounding_loss = F(31000000,2**30)
    check('Rational direction has extra curvature reserve', rounding_loss < F(1,16))
    step = F(1,10000000)
    promised = step*step/12
    reserve_decrease = F(7,32)*step*step-F(10**14,24)*step**4
    check('Finite-precision trial comparison can retain the stated decrease',
          reserve_decrease == F(17,96)*step**2 and reserve_decrease-promised/4 > promised,
          existence_decrease_with_reserve=str(reserve_decrease),
          trial_difference_interval_width=str(promised/4),
          selected_trial_certified_decrease_lower=str(reserve_decrease-promised/4))
    check('Weaker quarter-curvature bound alone needs its comparison loss stated',
          F(1,8)*step**2-F(10**14,24)*step**4 == promised and
          promised-promised/4 == 3*promised/4)

    sources = [Path(__file__), ROOT/'experiments/finite_saddle_escape_control_2026_09_27.py']
    notes = [ROOT/'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md',
             ROOT/'paper/FINITE_SADDLE_ESCAPE_INDEPENDENT_AUDIT_2026_09_27.md']
    sources.extend(p for p in notes if p.exists())
    result = dict(status='PASS', checks=checks,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  optical_records_evaluated=0, optical_forward_calls=0,
                  full18_recovery_proved=False)
    path = ROOT/'experiments/results/constructive_turbo_2026_09_27/finite_saddle_escape_independent_audit.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),objective_fourth_bound=str(objective4),report=str(path))))


if __name__ == '__main__':
    main()
