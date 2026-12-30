"""Independent three-dimensional vector ray generator for blind tests.

No fitting code, interval kernel or solver is used to generate the points.
The generator computes the transverse component tangent to the rear
interface directly, then selects the transmitted unit normal component.
"""
from __future__ import annotations

from fractions import Fraction as Q
from math import cos, sin, sqrt, tau
from random import Random


def ray(settings, t):
    x = list(map(float, settings))
    tx, ty, px, py = x[14:]
    px, py = px+6*tx, py+6*ty
    norm = sqrt(1+tx*tx+ty*ty)
    qx, qy = tx/norm, ty/norm
    for j in range(3):
        phi = tau*(x[6+j]+x[j]*t)
        u, v = x[3+j]*cos(phi), x[3+j]*sin(phi)
        incoming = qx, qy, sqrt(x[9+j]**2-qx*qx-qy*qy)
        scale = sqrt(1+u*u+v*v)
        normal = -u/scale, -v/scale, 1/scale
        projection = sum(a*b for a, b in zip(incoming, normal))
        distance = (3+u*px+v*py)/(projection*scale)
        if projection <= 0 or distance <= 0:
            raise ValueError('backward or absent glass segment')
        px += distance*qx
        py += distance*qy
        tangent = [a-projection*b for a, b in zip(incoming, normal)]
        axial = sqrt(1-sum(r*r for r in tangent))
        qx, qy, qz = [a+axial*b for a, b in zip(tangent, normal)]
        flight = 3+x[12 if j == 2 else 13]-distance*incoming[2]
        if qz <= 0 or flight <= 0:
            raise ValueError('backward or absent air segment')
        px += qx*flight/qz
        py += qy*flight/qz
    return px, py


def scenarios():
    rng = Random(690142)
    cases = {}

    def add(tag, points, e, source=None, known=None):
        rng.shuffle(points)
        cases[tag] = ([[str(a), str(b)] for a, b in points], str(e), source, known)

    def motor(tag, speeds, slopes, phases, d, n, e, noise=0, gap=8,
              indices=None, launch=(0, 0, 0, 0), copies=0, known=None):
        k = len(speeds)
        inactive = [0]*(3-k)
        ix = list(indices or ['1.54']*k)+[1]*(3-k)
        hardware = list(speeds)+inactive+list(slopes)+inactive+list(phases)+inactive
        hardware += ix+[d, gap]+list(launch)
        hardware = list(map(lambda v: Q(str(v)), hardware))
        shift = [Q(rng.randint(-5000, 5000), 37) for _ in range(2)]
        pts = []
        for i in range(n+1):
            image = ray(hardware, i/n)
            pts.append(tuple(Q(round((x+rng.uniform(-noise, noise))*100000), 100000)+b
                             for x, b in zip(image, shift)))
        src = dict(settings=list(map(str, hardware)), shift=list(map(str, shift)),
                   duration='1', active=k, noise_axis_mm=str(noise))
        add(tag, pts+pts[:copies], e, src, known)
        return pts

    base = motor('one.full', [1], [.213], [.11], 127, 180, '.48', known=1)
    motor('one.partial_negative', [-.36], [.293], [-.21], 153, 142, '.47', known=1)
    motor('one.noisy_duplicates', [1], [.25], [-.09], 181, 260, '.75',
          noise=.08, copies=35, known=1)
    motor('one.tilted', [.81], [.272], [.2], 155, 241, '.64',
          launch=(.013, -.011, 1.1, -1.7), known=1)
    motor('two.full', [1, 1], [.288, .269], [.14, .075], 182, 380, '.93')
    motor('two.open_noisy', [-.7, -.7], [.306, .301], [.21, .19], 181, 320, '.94',
          noise=.07, copies=10)
    motor('two.counter', [1, -1], [.311, .223], [.08, -.12], 195, 410, '.95')
    motor('two.three_lobes', [1, -2], [.145, .137], [.01, .04], 101, 420, '.57')
    motor('two.unequal_partial', [.87, -.51], [.181, .114], [.03, .07], 144, 310, '.56')
    motor('two.small_overlap', [1, 1], [.13, .183], [.1, .2], 110, 224, '.62')
    motor('two.rational_resonance', [2, -3], [.24, .217], [-.14, .18], 155, 700, '.96')
    motor('three.full', [1, 1, 1], [.304, .313, .31], [.01, -.02, .03], 189,
          590, '1.07')
    motor('three.noisy_partial', [.72]*3, [.303, .3, .314], [-.2, -.19, -.21],
          182, 410, '1.1', noise=.064)
    motor('three.counter', [1, -1, 1], [.312, .297, .311], [.05, -.04, 0],
          184, 580, '1.42')
    motor('three.different', [1, -1, 2], [.24, .197, .184], [.07, -.19, .23],
          112, 530, '.87')
    motor('three.slow_drift', [.8, .82, .77], [.315, .313, .31], [.05, .03, .05],
          192, 482, '1.1', launch=(.004, -.005, .25, -.15))
    motor('three.small_overlap', [-.62]*3, [.11, .132, .13], [.03, .005, -.03],
          103, 152, '.67')
    add('zero.single', [(12, 8)]*7, 0, known=1)
    add('zero.two', [(0, 0), (0, '1/100000000000000000000')], 0, known='NO')
    add('boundary.touch', [(0, 0), (2, 0)], 1, known=1)
    add('boundary.inside', [(0, 0), (2, 0)], 1+Q(1, 10**80), known=1)
    add('boundary.outside', [(0, 0), (2, 0)], 1-Q(1, 10**80), known='NO')
    add('adversarial.isolated', base+[(1000, 1000)], '.48', known='NO')
    add('adversarial.dense_duplicate', [(0, 0)]*1000+[(4, 0)], 1, known='NO')
    add('outside.connected_span', [(i, 0) for i in range(-212, 213)], '.6', known='NO')
    add('outside.wide_ring', [(Q(round(225000*cos(tau*i/800)), 1000),
                               Q(round(225000*sin(tau*i/800)), 1000))
                              for i in range(800)], '1.2', known='NO')
    add('connected.square', [(a, b) for i in range(-30, 31) for j in (-30, 30)
                             for a, b in ((i, j), (j, i))], '.61')
    add('adversarial.star', [(Q(round(i*1000*cos(tau*j/5)), 1000),
                              Q(round(i*1000*sin(tau*j/5)), 1000))
                             for j in range(5) for i in range(25)], '.59')
    add('adversarial.tangent_chain', [(i, 0) for i in range(12)], '.5')
    # A separate, fixed-seed stress block. Draw every parameter independently
    # with no inspection of the fitted count and no resampling of failures.
    rng = Random(8380017)
    for k in range(1, 4):
        for j in range(6):
            speeds = [rng.choice((-1, 1))*rng.randint(32, 155)/100 for _ in range(k)]
            slopes = [rng.randint(85, 310)/1000 for _ in range(k)]
            angles = [rng.randint(-500, 500)/1000 for _ in range(k)]
            indices = [rng.randint(145, 155)/100 for _ in range(k)]
            launch = [rng.randint(-12, 12)/1000 for _ in range(2)]
            launch += [rng.randint(-160, 160)/100 for _ in range(2)]
            motor('random.%02d' % ((k-1)*6+j+1), speeds, slopes, angles,
                  rng.randint(110, 195), 550, '1.1', noise=rng.randint(0, 7)/100,
                  gap=rng.randint(9, 14), indices=indices, launch=launch)
    return cases
