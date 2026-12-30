"""Exact time moments, parameter-envelope arithmetic and free identities.

No optical source, record, state, derivative or forward API is imported.
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import hashlib
import json

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def sqrt_upper(value, bits=48):
    value = F(value)
    if value < 0:
        raise ValueError('negative radicand')
    scale = 2**bits
    root = isqrt(value.numerator*scale*scale//value.denominator)
    if root*root*value.denominator != value.numerator*scale*scale:
        root += 1
    return F(root, scale)


def sup_rotor_envelope(distance, amplitudes, centered_phase_caps, speed_caps,
                       radius=F(199, 40)):
    """Whole-domain bound, never a forward value or optical sample."""
    U = (49, 44, 56)
    return F(distance)*sum(F(u)*F(a)*min(F(2), F(11, 630)*(F(z)+360*F(radius)*F(n)))
                           for u, a, z, n in zip(U, amplitudes, centered_phase_caps, speed_caps))


def rms_rotor_envelope(distance, amplitudes, centered_phase_caps, speed_caps,
                       variance=F(13333, 1600)):
    U = (49, 44, 56)
    return F(distance)*sum(F(u)*F(a)*min(F(2), F(11, 630)*sqrt_upper(F(z)**2+360**2*F(variance)*F(n)**2))
                           for u, a, z, n in zip(U, amplitudes, centered_phase_caps, speed_caps))


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.simplify(expression) == 0)

    x, y = sp.symbols('x y', real=True)
    zero('sine difference identity underlying global Lipschitz bound',
         sp.expand_trig(sp.sin(x+y)-sp.sin(x-y))-2*sp.cos(x)*sp.sin(y))
    zero('cosine difference identity underlying global Lipschitz bound',
         sp.expand_trig(sp.cos(x+y)-sp.cos(x-y))+2*sp.sin(x)*sp.sin(y))
    check('exact rational radians-per-degree upper coefficient', F(22, 7)/180 == F(11, 630))

    t, center, phase, speed = sp.symbols('t center phase speed', real=True)
    centered = phase+360*center*speed
    zero('centered speed-phase identity with physical degree units',
         phase+360*t*speed-(centered+360*(t-center)*speed))
    zero('radian phase conversion retains signed compensation',
         sp.pi*phase/180+2*sp.pi*t*speed-sp.pi*(phase+360*t*speed)/180)

    # Exact supplied times, without evaluating any trigonometric rotor values.
    moments = {}
    for count, dt, origin in ((1, F(1, 20), F(0)), (2, F(1, 3), F(-2)),
                              (5, F(2, 7), F(3, 2)), (200, F(1, 20), F(0))):
        times = tuple(origin+k*dt for k in range(count))
        mean = sum(times)/count
        variance = sum((time-mean)**2 for time in times)/count
        halfspan = (times[-1]-times[0])/2
        check(f'exact mean formula N{count}', mean == origin+F(count-1, 2)*dt)
        check(f'exact centered variance formula N{count}', variance == F(count*count-1, 12)*dt*dt)
        check(f'exact centered time radius N{count}', max(abs(time-mean) for time in times) == halfspan)
        check(f'centered time deviations have zero mean N{count}', sum(time-mean for time in times) == 0)
        zeta, dn = sp.symbols('zeta dn', real=True)
        phase_square_mean = sum((zeta+360*sp.Rational((time-mean).numerator, (time-mean).denominator)*dn)**2 for time in times)/count
        zero(f'exact compensated phase RMS identity N{count}',
             phase_square_mean-(zeta*zeta+360**2*sp.Rational(variance.numerator, variance.denominator)*dn*dn))
        moments[count] = (mean, variance, halfspan)
    mean, variance, halfspan = moments[200]
    check('native200 exact midpoint and halfspan', mean == halfspan == F(199, 40))
    check('native200 exact variance', variance == F(13333, 1600))
    check('native200 sup speed coefficient in degrees per Hz', 360*halfspan == 1791)
    check('native200 squared RMS speed coefficient', 360**2*variance == 1079973)
    check('centered RMS coefficient sharper than sup', 1079973 < 1791**2)
    check('continuous-window and sampled-window compensation differ', 360*F(5)-360*mean == 9)

    # Generic scalar envelope comparisons; these are differences/radii, not
    # selected optical states, trigonometric rows or observation records.
    for value in (F(0), F(1, 9), F(2), F(1079973)):
        bound = sqrt_upper(value)
        check(f'exact rational root enclosure {value}', bound >= 0 and bound*bound >= value)
        check(f'root upper enclosure precision {value}', bound == 0 or (bound-F(1, 2**48))**2 <= value)
    distance = F(200)
    amplitudes = (F(1, 8),)*3
    zero_caps = (F(0),)*3
    tiny_speed_caps = (F(1, 10000),)*3
    centered_sup = sup_rotor_envelope(distance, amplitudes, zero_caps, tiny_speed_caps)
    centered_rms = rms_rotor_envelope(distance, amplitudes, zero_caps, tiny_speed_caps)
    check('zero rotor changes produce zero envelope', sup_rotor_envelope(distance, amplitudes, zero_caps, zero_caps) == 0)
    check('zero wedge amplitudes retain rotor invisibility', sup_rotor_envelope(distance, zero_caps, (1, 2, 3), (4, 5, 6)) == 0)
    check('compensated scalar RMS envelope beats sup envelope', 0 < centered_rms < centered_sup)
    uncentered_absolute = distance*sum((49, 44, 56))*F(1, 8)*F(11, 630)*F(1, 10000)*(1791+3582)
    check('signed compensation retained before absolute values improves bound', centered_sup < uncentered_absolute)
    # Range cap is applied to each rotor before summing.
    saturated = sup_rotor_envelope(distance, amplitudes, (100000,)*3, (100000,)*3)
    check('trigonometric range caps prevent unbounded finite differences', saturated == distance*2*sum(F(u)*a for u, a in zip((49, 44, 56), amplitudes)))
    narrower = sup_rotor_envelope(distance, (F(1, 16),)*3, zero_caps, tiny_speed_caps)
    check('amplitude-cell refinement scales whole-domain transport', 2*narrower == centered_sup)
    check('geometry distance scaling is explicit', 2*sup_rotor_envelope(F(100), amplitudes, zero_caps, tiny_speed_caps) == centered_sup)

    # Free exact triangle-chain identities used for transported localization.
    fwv, f0v, f0v0, Y = sp.symbols('Fwv F0v F0v0 Y')
    zero('same-inner outer bridge identity', f0v-f0v0-((f0v-fwv)+(fwv-Y)+(Y-f0v0)))
    fhrv, fh0rv, fh0r0v = sp.symbols('Fhrv Fh0rv Fh0r0v')
    zero('full13 telescoping hardware then rotor identity', fhrv-fh0r0v-((fhrv-fh0rv)+(fh0rv-fh0r0v)))
    check('tau one eighth wedge modulus coefficient', F(1, 8)/50 == F(1, 400))
    check('N200 m12 repeated-row RMS multiplier below eleven', F(8, 3)**2*F(200, 12) < 11**2)
    rho, eta, outer = sp.symbols('rho eta outer', nonnegative=True)
    radius = sp.Rational(8, 3)*(rho+eta+outer)
    check('transport radius monotone in independently certified errors', all(sp.diff(radius, variable) > 0 for variable in (rho, eta, outer)))
    zero('same-record two-compatible residual budgets add', radius.subs(rho, eta)-sp.Rational(8, 3)*(2*eta+outer))
    L0, eta0, E = sp.symbols('L0 eta0 E', real=True)
    zero('strict profile-exclusion surplus is unchanged by transport', (L0-E)-eta0-(L0-(E+eta0)))

    paths = [
        'paper/SEVEN_DEGREE_ROTOR_TRANSPORT_2026_09_27.md',
        'experiments/seven_degree_rotor_transport_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_SIGN_DESIGN_2026_09_27.md',
        'paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'risley_lattice/hardware.py',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Free trigonometric identities, exact time moments and parameter-envelope arithmetic only.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'grid_count': 200, 'grid_step': '1/20', 'time_mean': str(mean),
        'time_variance': str(variance), 'time_halfspan': str(halfspan),
        'response_caps': [49, 44, 56], 'radians_per_degree_upper': '11/630',
        'centered_speed_sup_coefficient': 1791, 'centered_speed_rms_squared_coefficient': 1079973,
        'scalar_envelope_comparison': {'centered_sup': str(centered_sup), 'centered_rms_upper': str(centered_rms)},
        'conditional_inner_localization_proved': True,
        'outer_identifiability_proved': False, 'anchor_exact_fit_existence_proved': False,
        'hardware_transport_requires_separate_certificate': True,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    path = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_rotor_transport.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(path)}))


if __name__ == '__main__':
    main()
