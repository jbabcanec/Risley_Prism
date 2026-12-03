#!/usr/bin/env python3
"""Paired baseline/separable battery plus parity, derivative and clock checks.

Run from repo root:
  python experiments/separable_battery.py
  python experiments/separable_battery.py --checks-only
  python experiments/separable_battery.py --cases 1,20,22 --certify

The local optional .codex-deps directory supplies SciPy if installed there.
All recovered parameters are estimated blindly; truth is used only for targets
and evaluation. Success matches solve18_battery: max absolute error < 1e-3.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT/".codex-deps").is_dir():
    sys.path.insert(0, str(ROOT/".codex-deps"))
import argparse
import json
import time
import numpy as np
import scipy
from risley_lattice import battery_cases, vec2pat, solve18, RG, LO, HI, DT
from risley_lattice.separable import affine_geometry, ProjectedResidual, LINEAR, NONLINEAR
from risley_lattice.clockfree import solve18_clockfree


def checks():
    cases = battery_cases()
    worst = 0.0
    for v in cases:
        b, A = affine_geometry(v)
        y = vec2pat(v).ravel()
        relative = np.max(np.abs(b+A@v[LINEAR]-y))/max(1.0, np.max(abs(y)))
        worst = max(worst, relative)
    assert worst < 1e-7, worst
    print("CHECK affine/canonical worst scaled difference", worst, flush=True)
    rng = np.random.default_rng(701)
    jac_errors = []
    active_sets = set()
    for ci in (0, 19, 21):
        truth = cases[ci]
        y = vec2pat(truth).ravel() + 1e-3*np.sin(np.arange(400))
        for offset in (0.0, 0.001):
            q = truth[NONLINEAR] + offset*RG[NONLINEAR]*rng.uniform(-1, 1, 14)
            p = ProjectedResidual(truth, y, np.ones(400, bool), 200, 10)
            J = p.jac(q)
            active_sets.add(tuple(p.free))
            d = RG[NONLINEAR]*rng.uniform(-0.1, 0.1, 14)
            h = 1e-6
            fd = (p.fun(q+h*d)-p.fun(q-h*d))/(2*h)
            err = np.linalg.norm(fd-J@d)/max(1.0, np.linalg.norm(J@d))
            jac_errors.append(err)
            assert err < 2e-4, (ci+1, offset, err)
    print("CHECK reduced Jacobian worst relative error", max(jac_errors),
          "active sets", len(active_sets), flush=True)

    # Exercise active bounds explicitly; truth-derived cases above are interior.
    truth = cases[0]
    base, design = affine_geometry(truth)
    bound_errors = []
    bound_sets = set()
    for outside in ([250., 20., 8., -8.], [30., 0., -9., 9.]):
        target = base+design@np.asarray(outside)
        p = ProjectedResidual(truth, target, np.ones(400, bool), 200, 10)
        q = truth[NONLINEAR]
        J = p.jac(q)
        bound_sets.add(tuple(p.free))
        assert not p.free.all()
        d = RG[NONLINEAR]*rng.uniform(-0.01, 0.01, 14)
        h = 1e-6
        fd = (p.fun(q+h*d)-p.fun(q-h*d))/(2*h)
        error = np.linalg.norm(fd-J@d)/max(1.0, np.linalg.norm(J@d))
        bound_errors.append(error)
        assert error < 2e-4, error
    print("CHECK bounded reduced Jacobian worst relative error",
          max(bound_errors), "active sets", len(bound_sets), flush=True)
    # Sampling-grid parity beyond the standard 200-point recording.
    for n, duration in ((320, 16.0), (173, 8.65)):
        b, A = affine_geometry(truth, n, duration)
        y_long = vec2pat(truth, n, duration).ravel()
        assert np.max(abs(b+A@truth[LINEAR]-y_long)) < 1e-6

    a = cases[0]
    b = a.copy()
    b[:3] *= 0.5
    y = vec2pat(a, 200, 10)
    assert np.array_equal(y, vec2pat(b, 200, 20))
    result = solve18_clockfree(y)
    assert result is not None
    err_a = np.max(np.abs(result.to_physical(0.05)-a))
    err_b = np.max(np.abs(result.to_physical(0.1)-b))
    assert max(err_a, err_b) < 1e-3
    # Independently check that the fitted clock-free result recreates the scan.
    assert np.mean((vec2pat(result.to_physical(0.1), 200, 20)-y)**2) < 1e-12
    for dt in (0, -1, np.nan, np.inf):
        try:
            result.to_physical(dt)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid sampling interval accepted")
    try:
        solve18(np.zeros((200, 2)), completion="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid completion accepted")
    print("CHECK clock-scale witness: bitwise identical; recovered errors",
          err_a, err_b, flush=True)
    return {"affine_scaled_error":worst, "jacobian_relative_error":max(jac_errors),
            "active_sets":len(active_sets), "clock_error":max(err_a,err_b)}


def run(indices, output, certify=False, append=False, hybrid=False):
    cases = battery_cases()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if append else "w", encoding="utf-8") as f:
        for ci in indices:
            truth = cases[ci-1]
            pattern = vec2pat(truth)
            rows = {}
            modes = ("hybrid",) if hybrid else (
                ("standard", "separable") if ci%2 else ("separable", "standard"))
            for mode in modes:
                start = time.perf_counter()
                x, mse, how, info = solve18(pattern, completion=mode)
                seconds = time.perf_counter()-start
                error = float(np.max(abs(x-truth))) if x is not None else None
                r = {"case":ci, "mode":mode, "seconds":seconds,
                     "max_error":error, "mse":mse, "route":how,
                     "success":error is not None and error<1e-3,
                     "parameters":x.tolist() if x is not None else None,
                     "numpy":np.__version__, "scipy":scipy.__version__}
                if certify and mode in ("separable", "hybrid") and r["success"]:
                    from risley_lattice import data_floor, certify_det2
                    smask = info.get("mask", np.ones(len(pattern), bool))
                    from risley_lattice.ivx import MarginError
                    try:
                        eta = max(2*data_floor(truth, pattern, smask), 1e-12)
                        cert = certify_det2(x, pattern, eta, smask)
                        r["certificate_ok"] = bool(cert["ok"])
                        r["certificate_covered"] = bool(cert["ok"] and
                            np.all(abs(x-truth)<=cert["b"]))
                        r["certificate_eta"] = eta
                        if not cert["ok"]:
                            r["certificate_reason"] = cert["reason"]
                    except MarginError as exc:
                        r["certificate_ok"] = False
                        r["certificate_covered"] = False
                        r["certificate_reason"] = str(exc)
                f.write(json.dumps(r)+"\n")
                f.flush()
                rows[mode] = r
                print(ci, mode, "OK" if r["success"] else "FAIL",
                      "seconds", round(seconds,3), "error", error,
                      "mse", mse, how, flush=True)
            if not hybrid:
                a, b = rows["standard"], rows["separable"]
                print("PAIR", ci, "speedup", round(a["seconds"]/b["seconds"],2),
                      flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(map(str,range(1,31))))
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--skip-checks", action="store_true")
    ap.add_argument("--certify", action="store_true")
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--output", type=Path,
                    default=ROOT/"experiments/results/separable_battery.jsonl")
    args = ap.parse_args()
    if not args.skip_checks:
        checks()
    if not args.checks_only:
        run([int(x) for x in args.cases.split(",")], args.output, args.certify, args.append, args.hybrid)
