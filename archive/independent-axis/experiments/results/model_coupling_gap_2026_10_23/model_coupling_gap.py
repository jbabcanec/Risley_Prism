"""Per-axis model (reverse_problem_v2/core.py via risley_lattice.model.vec2pat)
versus the coupled vector-Snell model (research/full18 structural_rivals.forward),
same 18 parameters, 200 samples at 20 Hz. Reports the maximum pattern
discrepancy. Run from the repository root."""
import sys, itertools, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'research/full18/continuation_2026_10_13/global_exclusion')
from risley_lattice.model import vec2pat, battery_cases
import structural_rivals as SR
def coupled(v):
    # ours: [N1..3, ax1..3, ay1..3, ng1..3, d_W, gap, bm_ax, bm_ay, bm_px, bm_py]
    # theirs: [N1..3, a1..3, phi1..3, n1..3, beta_x, beta_y, b_x, b_y, g, d]
    th = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
          v[14], v[15], v[16], v[17], v[13], v[12]]
    y, J, g = SR.forward(th)
    return y.reshape(200, 2)
cases = battery_cases()
v = cases[0].copy(); v[3:6] *= 0.05; v[14:16] *= 0.05; v[16:18] *= 0.1
A = vec2pat(v, 200, 10.0); B = coupled(v)
print(f"paraxial check: max|ax|={np.abs(v[3:6]).max():.2f} deg, max|delta|={np.abs(A-B).max():.2e}, pattern size={np.abs(A).max():.1f}")
print(f"{'case':>4} {'max|ax| deg':>11} {'|beam| deg':>10} {'pattern size':>12} {'max|delta|':>10} {'rel':>8}")
for i, v in enumerate(cases):
    A = vec2pat(v, 200, 10.0)
    try:
        B = coupled(v)
    except ArithmeticError as e:
        print(f"{i+1:>4} {np.abs(v[3:6]).max():11.2f} {np.abs(v[14:16]).max():10.2f} {np.abs(A).max():12.1f}  coupled model refuses: {e}")
        continue
    d = np.abs(A - B).max(); s = np.abs(A).max()
    print(f"{i+1:>4} {np.abs(v[3:6]).max():11.2f} {np.abs(v[14:16]).max():10.2f} {s:12.1f} {d:10.2e} {d/s:8.1e}")
