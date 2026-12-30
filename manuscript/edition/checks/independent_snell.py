"""Independent floating-point replay of the coupled, ordered three-prism model.

Run from the Wedge repository root with Python and NumPy. Only public input
records are read. No project modules or interval libraries are imported.
The three-dimensional tracer intersects planes in a single laboratory frame.
These are numerical cross-checks, without certified rounding guarantees.
"""
from pathlib import Path
import json
import numpy as np

ARCHIVE = Path("research/full18/blind_full_prior_2026_12_01")
FAST_RECORD = Path("paper_optics/working/data/800Hz/new120.json")
AXIS = np.array([0., 0., 1.])


def dot(a, b):
    # Bilinear product also supports the analytic complex-step extension.
    return (a * b).sum(axis=-1, keepdims=True)


def unit(a):
    return a / np.sqrt(dot(a, a))


def require_positive(values, test):
    if not np.all(np.real(values) > 0):
        raise ValueError(test)


def refract(ray, normal, ratio):
    incident = dot(ray, normal)
    require_positive(incident, "backward or grazing incidence")
    tangent = ratio * (ray - normal * incident)
    radicand = 1 - dot(tangent, tangent)
    require_positive(radicand, "critical incidence or total internal reflection")
    return tangent + np.sqrt(radicand) * normal


def intersect(point, ray, height, normal):
    numerator = dot(height * AXIS - point, normal)
    denominator = dot(ray, normal)
    require_positive(numerator, "plane behind the launch point")
    require_positive(denominator, "backward or grazing ray")
    return point + ray * (numerator / denominator)


def positions(x, times):
    """Rates in Hz, angles in radians, lengths in mm. Return signed screen mm."""
    rates, angles, phases, indices = x[:3], x[3:6], x[6:9], x[9:12]
    distance, gap, ax, ay, bx, by = x[12:]
    point = np.array([bx, by, -6.])
    ray = unit(np.array([np.tan(ax), np.tan(ay), 1.]))
    for k in range(3):
        vertex = k * (3 + gap)
        point = intersect(point, ray, vertex, AXIS)
        ray = refract(ray, AXIS, 1 / indices[k])
        theta = phases[k] + 2 * np.pi * rates[k] * times
        gradient = np.tan(angles[k])
        normal = unit(np.stack([-gradient * np.cos(theta),
                                -gradient * np.sin(theta),
                                np.ones_like(theta)], axis=-1))
        point = intersect(point, ray, vertex + 3, normal)
        require_positive(point[..., 2] - vertex, "nonpositive glass thickness")
        ray = refract(ray, normal, indices[k])
        require_positive(ray[..., 2], "nonforward exit")
    screen = intersect(point, ray, 9 + 2 * gap + distance, AXIS)
    return screen[..., :2]


def degree_record(x):
    y = np.array(x, dtype=float)
    y[3:9] = np.deg2rad(y[3:9])
    y[14:16] = np.deg2rad(y[14:16])
    return positions(y, np.arange(200) / 20) * 1000


def draw(rng):
    return np.r_[rng.uniform(-3.499, 3.499, 3), rng.uniform(-17.99, 17.99, 3),
                 rng.uniform(-90, 90, 3), rng.uniform(1.4501, 1.5499, 3),
                 rng.uniform(50, 200), rng.uniform(2, 15),
                 rng.uniform(-1.999, 1.999, 2), rng.uniform(-5, 5, 2)]


def replay_archive(stem, accepted):
    archive = json.loads((ARCHIVE / (stem + ".json")).read_text(encoding="utf8"))
    rng = np.random.default_rng(archive["seed"])
    discrepancies, discarded = [], 0
    for row in archive["rows"]:
        while True:
            sample = draw(rng)
            try:
                truth = degree_record(sample)
                break
            except ValueError as exc:
                discarded += 1
                print("  Rejected draw before index", row["index"], str(exc))
                if discarded > archive["no_light"]:
                    raise
        np.testing.assert_allclose(sample, row["truth"], rtol=0, atol=1e-12)
        obs = np.round(truth) + rng.integers(-5, 6, (200, 2))
        if not row["solved"]:
            continue
        found = row["found"]
        fit = degree_record(np.hstack([found[key] for key in (
            "speeds_turns_per_s", "wedge_angles_deg", "thick_side_at_start_deg",
            "glass", "screen_mm", "gap_mm", "tilt_deg", "offset_mm")]))
        err = np.abs(fit - obs).max()
        discrepancies.append(abs(row["max_error_um"] - err))
        if row["index"] == 191:
            print("  Record 191 generator, fit, mutual maxima in um",
                  np.abs(truth - obs).max(), err, np.abs(truth - fit).max())
    print(stem, len(discrepancies), "fits. Worst residual difference in um",
          max(discrepancies), "discarded", discarded)
    np.testing.assert_equal(len(discrepancies), accepted)
    np.testing.assert_equal(discarded, archive["no_light"])
    np.testing.assert_array_less(max(discrepancies), 1e-7)


def fast_record():
    record = json.loads(FAST_RECORD.read_text(encoding="utf8"))
    for key, ceiling in (("truth", 5.5), ("fit", 5.342)):
        x = np.array(record[key])
        x[3:6] = np.arctan(x[3:6])
        x[6:9] *= 2 * np.pi
        x[14:16] = np.arctan(x[14:16])
        residual = positions(x, np.arange(200) / 800) * 1000 - record["observations_um"]
        print("120 Hz", key, "largest coordinate residual in um", np.abs(residual).max())
        np.testing.assert_array_less(np.abs(residual).max(), ceiling)


def conditioning():
    times = np.arange(17) / 20
    scale = np.r_[np.ones(3), np.deg2rad(np.ones(6)), np.ones(3)*.01,
                  1, 1, np.deg2rad(np.ones(2)), 1, 1]
    for angle, component, reference in (
            (10., None, 0.0498), (0.01, None, 0.000122),
            (0.001, 11, 0.9995), (0.0001, 8, 0.9997)):
        x = np.r_[1.3, -1.9, .7, np.deg2rad([12, 9, angle, 10, -13, 6]),
                  1.475, 1.525, 1.5, 125, 8, np.deg2rad([1, -1.5]), 2, -3]
        step = 1e-20
        jac = np.stack([positions(x + 1j * step * v * scale, times).imag.ravel()
                        for v in np.eye(18)], axis=1)
        jac *= 1000 / (step * np.sqrt(2 * len(times)))
        _, singular, vt = np.linalg.svd(jac, full_matrices=False)
        check = singular[-1] if component is None else abs(vt[-1, component])
        print("Figure 8 at", angle, "degrees. Computed", check, "printed", reference)
        np.testing.assert_allclose(check, reference, rtol=0.002, atol=0)


if __name__ == "__main__":
    replay_archive("realistic_results_20261210", 199)
    replay_archive("realistic_known_glass_results_20261211", 100)
    fast_record()
    conditioning()

