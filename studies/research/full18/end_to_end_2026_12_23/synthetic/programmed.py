"""Additional existence theorem for the fixed programmable three-prism design."""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from research.full18.robust_replication_2026_12_23 import planner
from research.full18.window_inverse_2026_12_22 import translation


KIND = 'programmed_three_ideal_theorem_v1'


@lru_cache(None)
def check_optics():
    # The original checker imports optics by its script-local name. Execute it
    # with its own import path and interpreter so no unrelated module can win.
    path = Path(planner.__file__).with_name('certificate.py').resolve()
    subprocess.run([sys.executable, '-E', '-s', '-B', str(path)], cwd=path.parent,
                   check=True, capture_output=True, timeout=90,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if not Q('0.0222')*(8+Q('.9')) < Q(1, 5):
        raise ArithmeticError('insufficient programmable speed margin')


def witness(p, e):
    # A single translated origin covering all points defines a valid chart.
    disk = translation.decide([(0, 0)], p, Q(8), max_pairs=4096)
    if disk['status'] != 'YES':
        return None
    if not translation.verify([(0, 0)], p, Q(8), disk):
        raise ArithmeticError('disk center failed exact replay')
    walk = planner.tour(p, e)
    if not walk:
        return None
    if (walk[0] != walk[-1] or set(walk) != set(p) or
            any(planner.squared(a, b) > 4*e*e for a, b in zip(walk, walk[1:]))):
        raise ArithmeticError('invalid spanning walk')
    check_optics()
    index = {point: i for i, point in enumerate(p)}
    return dict(kind=KIND, count=3, status='FEASIBLE', upper_mm=str(e),
                disk=disk, closed_walk_indices=[index[v] for v in walk],
                walk_index_order='sorted_unique_xy',
                motor_claim='ideal continuous equal-mean control within 20 percent',
                finite_commands=False)
