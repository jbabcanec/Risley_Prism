"""Write the example scans. Run from the repository root: python -m examples.make_examples"""
import json
from pathlib import Path

import numpy as np

from risley.model import NAMES, light_passes, spots

HERE = Path(__file__).resolve().parent
SETUP = np.array([0.065, -0.095, 0.035,
                  0.020, 0.035, -0.030, 0.015, 0.025, -0.020,
                  0.205, 0.080, 0.110, -0.120, 0.150, 0.095,
                  1.475, 1.525, 1.500, 125 / 3, 8 / 3, 0.0175, -0.0262, 2 / 3, -1.0])
STEP = 0.0003          # noisy.csv is rounded to this grid
SHIFT = 5              # and moved by up to this many steps, so every coordinate is within 0.00165


TILTED = SETUP.copy()  # the same prisms with the laser tilted by 10 degrees and moved off the axis
TILTED[20:22] *= np.tan(np.radians(10)) / np.hypot(*SETUP[20:22])
TILTED[22:24] *= (8 / 3) / np.hypot(*SETUP[22:24])


def save(name, text):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def write(name, setup, seed=None):
    exact = spots(setup, np.arange(200))
    assert light_passes(setup, np.arange(200))
    if seed is None:
        rows = ["%r,%r\n" % (float(a), float(b)) for a, b in exact]
    else:
        steps = np.round(exact / STEP).astype(int) + np.random.default_rng(seed).integers(-SHIFT, SHIFT + 1, exact.shape)
        rows = ["%.4f,%.4f\n" % (a * STEP, b * STEP) for a, b in steps]
        print("%s: largest error %.6f" % (name, np.max(abs(steps * STEP - exact))))
    save(name, "x,y\n" + "".join(rows))


def main():
    write("exact.csv", SETUP)
    write("noisy.csv", SETUP, seed=1)
    write("noisy_tilted_laser.csv", TILTED, seed=2)
    truth = {"exact.csv and noisy.csv": SETUP, "noisy_tilted_laser.csv": TILTED}
    save("truth.json", json.dumps({k: dict(zip(NAMES, v.tolist())) for k, v in truth.items()}, indent=1) + "\n")


if __name__ == "__main__":
    main()
