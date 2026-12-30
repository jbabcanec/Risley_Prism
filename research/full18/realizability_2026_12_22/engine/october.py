"""Explicit, unbudgeted bridge to the November exact October-prior decision.

Only rational timed records and ordered equal-step records normalized to
Problem.slots are admitted. A fixed record may have repeated times. Grid
times must be strictly increasing from zero. The backend binds the exact
normalized rows and allowance. A surrounding engine receipt binds the
original mode and deadline with Problem.stamp.

The zero-second options disable optional proposal accelerators. The exact
proof search has no time or memory guarantee useful for scheduling.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .problem import Problem


_BACKEND = (Path(__file__).resolve().parents[2] /
            "total_decision_2026_11_18" / "decide_workpiece.py")
_MODEL = "coupled_vector_snell_three_prism"
_KINDS = {
    "YES": frozenset((
        "rational_flat_stack", "mixed_timed_chart_v1", "timed_dyadic_chart_v1",
        "verified_clock20_chart", "primitive_element_v1", "algebraic_graph_model_v1",
    )),
    "NO": frozenset((
        "screen_support", "short_time_motion", "polynomial_contradiction",
        "snell_endpoint_motion_v1", "signed_action_probe_v1", "phase_origin_fejer_v1",
        "modulated_rotor_support_v1", "quarter_turn_spectral_support_v1",
        "geometry_affine_separation_v1", "geometry_helly_cover_v1",
        "lifted_agreement_cover_v1",
    )),
}


def _input(p):
    if (not isinstance(p, Problem) or p.prior != "october" or p.ordered is not True
            or p.mode not in ("timed", "grid")):
        raise ValueError("exact October replay needs timed or ordered grid observations")
    if p.mode == "grid" and len(p.points) > 1 and p.deadline == 0:
        raise ValueError("a zero deadline admits no positive grid step")
    times = p.slots
    if times is None or not p.legal_times(times):
        raise ValueError("invalid normalized observation times")
    rows = [[str(t), str(x), str(y)] for t,(x,y) in zip(times, p.points, strict=True)]
    eps = str(p.epsilon)
    encoded = json.dumps([rows, eps], separators=(",", ":")).encode("ascii")
    record = {"model": _MODEL, "epsilon": eps,
              "timestamps": [r[0] for r in rows], "observations": [r[1:] for r in rows]}
    return record, sha256(encoded).hexdigest()


def _matches(result, record, digest):
    if type(result) is not dict or type(result.get("certificate")) is not dict:
        return False
    status = result.get("status")
    kind = result["certificate"].get("kind")
    return (type(status) is str and status in _KINDS
            and type(kind) is str and kind in _KINDS[status]
            and result.get("model") == _MODEL and type(result.get("samples")) is int
            and result["samples"] == len(record["timestamps"])
            and result.get("epsilon") == record["epsilon"]
            and result.get("timed_workpiece_sha256") == digest)


def _run(record, original=None):
    with TemporaryDirectory(prefix="wedge-october-") as scratch:
        directory = Path(scratch)
        source = directory / "input.json"
        source.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
        command = [sys.executable, "-B", str(_BACKEND), str(source),
                   "--fit-seconds", "0", "--exact-seconds", "0"]
        if original is not None:
            receipt = directory / "receipt.json"
            receipt.write_text(json.dumps(original, allow_nan=False), encoding="utf-8")
            command.extend(["--verify", str(receipt)])
        proc = subprocess.run(
            command, cwd=directory, stdin=subprocess.DEVNULL, capture_output=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True,
        )
        return json.loads(proc.stdout)


def decide(p):
    """Return an original November decision, propagating execution failures."""
    record, digest = _input(p)
    result = _run(record)
    if not _matches(result, record, digest):
        raise ValueError("unexpected or unbound October decision")
    return result


def check(p, original_result):
    """Rebuild the exact caller input and require an affirmative backend replay."""
    try:
        record, digest = _input(p)
        if not _matches(original_result, record, digest):
            return False
        reply = _run(record, original_result)
        return (type(reply) is dict and reply.get("verified") is True
                and reply.get("status") == original_result["status"])
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, KeyError,
            ArithmeticError, RecursionError, AttributeError):
        return False
