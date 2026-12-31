"""The direct solver at high rotation speeds, in Hz.

The spots are computed for a camera with FRAMES exposures per second and rotor speeds in Hz. The
solver receives the 200 spots and nothing else about the setup. It works in turns per exposure, so
the speeds it returns are multiplied by the frame rate at the end.

Runs: the three setups of setups.py with the speeds replaced by 455, -320 and 130 Hz, with exact
spots and with errors of up to 5.5 um. Then one run with a speed above half the frame rate, which
no solver can read from equally spaced exposures.

    python -B run_speed.py
"""
import time

import numpy as np

import direct24                                          # first: it sets the path to the December 29 files
import model24
from setups import SETUPS

FRAMES = 1000.0
PER_SECOND = 20.0                                        # exposures per second inside the solver


def scan(setup, speeds_hz, errors):
    x = np.array(setup, float)
    x[0:3] = speeds_hz
    screen, ok = model24.forward_batch(x[None, :], check_physical=True, times=np.arange(200) / FRAMES)
    assert ok[0], "the light does not pass"
    data = screen[:, 0].reshape(200, 2)
    if errors:
        rng = np.random.default_rng(20261229)
        data = (np.round(data * 1000) + rng.integers(-5, 6, data.shape)) / 1000
    return x, data


def run(name, speeds_hz, errors):
    truth, data = scan(SETUPS[name], speeds_hz, errors)
    t0 = time.perf_counter()
    table, (y, size) = direct24.solve(data, direct24.read_speeds(data[:, 0] + 1j * data[:, 1]))
    seconds = time.perf_counter() - t0
    x = direct24.to_setup(y)
    x[0:3] *= FRAMES / PER_SECOND
    print("%-10s speeds %-22s %-12s %.2f s   returned %s Hz   misfit %.3g um   largest speed error %.2g Hz   largest error of the other 21 numbers %.2g"
          % (name, speeds_hz, "with errors" if errors else "exact", seconds, np.round(x[0:3], 4), size,
             np.max(abs(x[0:3] - truth[0:3])), np.max(abs(x[3:] - truth[3:]))), flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    print("camera: %g exposures per second, 200 exposures" % FRAMES)
    for errors in (False, True):
        for name in SETUPS:
            run(name, (455.0, -320.0, 130.0), errors)
    print("one speed above half the frame rate")
    run("reference", (620.0, -320.0, 130.0), False)
