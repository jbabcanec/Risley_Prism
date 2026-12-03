"""Reproduce blind phase lifting on fresh scanner/clock pairs and independent replay."""

from fractions import Fraction as Q
from random import Random
import argparse
import time
import numpy as np

import phase_lift as lift
import mixed_replay
import stock
import stock_search


def pattern(chart, clock, eps, width):
    """Quantize rigorous screen midpoints and intersect two readings at each time."""
    result = stock.timed_trace.trace_rays(clock, chart, 128)
    assert result is not None
    times, pairs = [], []
    for t, hit in zip(clock, result[0], strict=True):
        centers = [Q(round(10**7 * (a.lower + a.upper) / 2), 10**7) for a in hit]
        times.extend([t, t])
        pairs.extend(tuple(y + sign * (eps - width) for y in centers) for sign in (1, -1))
    return times, pairs


def check(name, profile, chart, clock, *, eps=Q(1, 100), width=Q(1, 1000), wide=False):
    times, pairs = pattern(chart, clock, eps, width)
    full = profile == "full18"

    def replay(candidate):
        if full:
            result = mixed_replay.mixed_result(times, pairs, eps, candidate, exact_fallback=False)
            return result and stock.public.header(times, pairs, eps) | result
        return stock.stock_result(times, pairs, eps, candidate, profile, exact_contact=False)

    def verifies(result):
        return (
            stock.public.verify_result(times, pairs, eps, result)
            if full
            else stock.verify(times, pairs, eps, profile, result)
        )

    assert verifies(replay(chart)), f"inadmissible planted scanner {name}"
    diagnostics = {}
    start = time.perf_counter()
    proposals = lift.proposed_wide if wide else lift.proposed_charts
    for j, candidate in enumerate(proposals(times, pairs, eps, profile, diagnostics=diagnostics), 1):
        result = (
            replay(candidate) if full else stock_search.fit_at(times, pairs, eps, profile, candidate)
        )
        if result:
            assert verifies(result)
            return {
                "case": name,
                "clock": len(clock),
                "chart": j,
                "wall_s": round(time.perf_counter() - start, 3),
                **diagnostics,
            }
    return {
        "case": name,
        "clock": len(clock),
        "chart": None,
        "wall_s": round(time.perf_counter() - start, 3),
        **diagnostics,
    }


def settings(active, signs, rotation, phase):
    chart = lift.bench.bounds.stock_domain(active, signs).chart_at()
    for j, v, p in zip(active, rotation, phase, strict=True):
        chart[f"v{j}"], chart[f"p{j}"] = v, p
    chart.update(d=Q(119), g=Q(23, 4), tx=Q(1, 65), ty=-Q(1, 91), bx=Q(1, 3), by=Q(-2, 5))
    return chart


def cases():
    pair = settings((1, 3), (-1, 1), (Q(1, 165), Q(-1, 214)), (Q(1, 3), Q(-1, 5)))
    yield (
        "dropped exposures and four jitter residues",
        "pair",
        pair,
        [Q(13, 7) + 85 * i + Q([0, 5, -3, 2][i % 4], 100) for i in range(57) if i % 11 != 8],
    )
    triple = settings(
        (1, 2, 3), (1, -1, -1), (Q(-1, 21), Q(1, 13), Q(1, 5)), (Q(-1, 2), Q(1, 5), Q(2, 3))
    )
    yield (
        "nonrepeating offsets and signed wedges",
        "triple",
        triple,
        [Q(7, 11) + 137 * i + Q((i * i * 5 + 11 * i) % 79, 3000) for i in range(47)],
    )
    yield (
        "uniform cadence with coincident residual phases",
        "triple",
        triple,
        [Q(19, 13) + 263 * i for i in range(64)],
    )
    broad = settings(
        (1, 2, 3), (1, -1, 1), (Q(1, 12), Q(-1, 15), Q(1, 5)), (Q(1, 20), Q(-1, 17), Q(1, 10))
    )
    broad.update(
        r1=Q(1, 17), r2=Q(-1, 12), r3=Q(1, 9), n1=Q(147, 100), n2=Q(163, 100), n3=Q(171, 100)
    )
    yield (
        "three distinct free glasses and wedge magnitudes",
        "full18",
        broad,
        [Q(41) * i + Q((i * i * 3 + 7 * i) % 31, 800) for i in range(65)],
    )


def wide_cases():
    narrow = list(cases())
    rng = Random(19019)
    clock = [
        Q(13, 11) + 70 * i + Q(109 * rng.randrange(-10000, 10001), 100003 + 2 * i) for i in range(47)
    ]
    yield "wide nonlattice regression", *narrow[1][1:3], clock
    rng = Random(8126)
    clock = [
        Q(-13, 17) + 111 * i + Q(93 * rng.randrange(-2000, 2001), 10007 + 6 * i) for i in range(59)
    ]
    yield "independent wide irregular pair", *narrow[0][1:3], clock
    rng = Random(3871)
    clock = [Q(9, 17) + 96 * i + Q(31 * rng.randrange(-1000, 1001), 5501 + 4 * i) for i in range(54)]
    yield "wide irregular glass and wedge control", *narrow[-1][1:3], clock


def coarse_collision():
    rng = Random(91613)
    _, profile, source, _ = list(cases())[-1]
    # atan(3/7) - atan(-2/5) = pi/4. The two rates differ by exactly
    # 5 Hz, giving identical phases per 50-second cadence. Even offsets in
    # signed exposure index force the estimator's fitted cadence to 50.
    source.update(v1=Q(-2, 5), v2=Q(3, 7), v3=Q(1, 15))
    jitter = [Q(0)] + [Q(rng.randrange(-9000, 9001), 10007 + 2 * j) for j in range(1, 32)]
    clock = [50 * (n + 31) + jitter[abs(n)] for n in range(-31, 32)]
    assert lift.clock_coordinates(clock)[0] == 50
    return "exact coarse collision resolved by irregular offsets", profile, source, clock


def check_windings():
    """Compare modular interval selection with exhaustive small rational oracles."""
    rng = Random(384281)
    for _ in range(300):
        a = Q(rng.randint(-25, 25), 31)
        f = Q(rng.randint(-80, 80), 57)
        period = Q(rng.randint(2, 120), rng.randint(1, 5))
        cap = Q(3, 2)
        epoch = Q(rng.randint(-309, 503), rng.randint(1, 30))
        angle = Q(rng.randint(-113, 117), rng.randint(1, 50))
        k = lift._winding(a, f, period, cap, origin_phase=(angle, epoch))
        candidates = list(range((-cap * period - a).__ceil__(), (cap * period - a).__floor__() + 1))

        def legal(j):
            q = 2 * (angle - epoch * (a + j) / period)
            return abs(q - round(q)) <= Q(1, 10)

        def distance(j):
            return abs(j - (period * f - a))

        allowed = [j for j in candidates if legal(j)]
        choices = allowed or candidates
        assert (k is None and not choices) or (
            k in choices and distance(k) == min(map(distance, choices))
        )
    # This interval contains trillions of integers. The count is logarithmic
    # in the rational modulus and the maximum winding displacement.
    p = Q(10**13)
    k = lift._winding(Q(1, 3), Q(4, 7), p, Q(3), origin_phase=(Q(1, 8), p / 11))
    q = 2 * (Q(1, 8) - (Q(1, 3) + k) / 11)
    assert abs(q - round(q)) <= Q(1, 10)


def check_fft_parity():
    """Compare FFT values and normalized peak locations against direct sums."""
    rng = np.random.default_rng(29041)
    integer = np.array([-31, -16, -15, -2, 0, 2, 2, 7, 16, 21, 31])
    offsets = rng.uniform(-4, 4, size=len(integer))
    fine = np.linspace(-2, 2, 17)
    phasors = np.exp(-2j * np.pi * offsets[:, None] * fine)
    spectrum = lift.offset_spectrum
    for length in (15, 16, 63):
        coarse = np.arange(length) / length - 0.5
        left = np.exp(-2j * np.pi * coarse[:, None] * integer)
        for values in (
            np.ones(len(integer)),
            rng.normal(size=len(integer)) + 1j * rng.normal(size=len(integer)),
        ):
            result = spectrum._fft_correlate(integer, phasors, values, length)
            np.testing.assert_allclose(result, (left * values) @ phasors, atol=2e-12, rtol=2e-12)
        for row in (0, 1, length - 1):
            target = np.exp(2j * np.pi * (coarse[row] * integer + fine[5] * offsets))
            centered = target - target.mean()
            strengths = spectrum._strength((left * centered) @ phasors, left @ phasors, len(target))
            assert np.unravel_index(np.argmax(strengths), strengths.shape) == (row, 5)
            assert spectrum._fft_peak(integer, offsets, fine, length, centered) == (row, 5)


def random_full18(count):
    """Independent bounded full18 controls, with a new scanner and clock per draw."""
    rng = Random(78458310)
    for case in range(count):
        chart = settings((1, 2, 3), (1, 1, 1), (Q(0),) * 3, (Q(0),) * 3)
        for j in (1, 2, 3):
            chart.update(
                {
                    f"r{j}": Q(rng.choice((-1, 1)) * rng.randint(35, 145), 1000),
                    f"p{j}": Q(rng.randint(-120, 120), 1000),
                    f"v{j}": Q(rng.randint(-260, 260), 1000),
                    f"n{j}": Q(rng.randint(137, 178), 100),
                }
            )
        chart.update(g=Q(rng.randint(3, 11)), d=Q(rng.randint(65, 155)))
        cadence, offset = rng.randint(23, 184), Q(rng.randint(1, 100), 13)
        clock = [offset + cadence * i + Q(rng.randint(-6, 6), 500) for i in range(51)]
        yield f"seed 78458310 draw {case}", "full18", chart, clock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-full18", type=int, default=0, metavar="COUNT")
    args = parser.parse_args()
    check_fft_parity()
    check_windings()
    for scenario in cases():
        result = check(*scenario)
        print(result, flush=True)
        assert result["chart"] is not None
    for scenario in wide_cases():
        result = check(*scenario, wide=True)
        print(result, flush=True)
        assert result["chart"] is not None
    result = check(*coarse_collision(), width=Q(1, 100000), wide=True)
    print(result, flush=True)
    assert result["chart"] is not None
    for scenario in random_full18(args.random_full18):
        print(check(*scenario, width=Q(1, 10000)), flush=True)
