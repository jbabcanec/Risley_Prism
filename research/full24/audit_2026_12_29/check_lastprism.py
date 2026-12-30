"""Growth of the spot on the other roots of the last prism.

One general wedge followed by air to the screen. Incoming ray: transverse point
p at the entrance vertex plane, slope r. Null coordinates v_+ = v_x + i v_y,
v_- = v_x - i v_y. With zeta = exp(i theta) -> infinity the limiting hit point
has axial coordinate tau_a = -p_-/r_- measured from the entrance vertex.

Predictions for the + coordinate of the spot, y_+ = y_x + i y_y:
    sheet (+,-):  y_+ / zeta  ->  -sigma_b+ (h + D - tau_a)
    sheet (-,+):  y_+ / zeta  ->  -sigma_a+ (h + D - tau_a)
    sheet (-,-):  y_+ / zeta  ->  a nonzero constant (no closed form checked here)
    sheet (+,+):  y -> p + (h + D) r, the spot of the bare beam
where D is the distance from the exit vertex to the screen.
"""
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wedges import draw_general, physical
from check_infinity import spot_angles, H, L0

mp.mp.dps = 80
rng = random.Random(3)
while True:
    W = draw_general(rng)
    if physical(W):
        break
W = [mp.mpf(v) for v in W]
for j in (1, 2):                      # prisms 2 and 3 are air
    W[15 + j] = mp.mpf(1)
    W[3 + 2 * j] = W[4 + 2 * j] = W[9 + 2 * j] = W[10 + 2 * j] = mp.mpf(0)

h = H[0]
D = (W[19] + H[1]) + (W[19] + H[2]) + W[18]
s0 = (W[20], W[21])
p = (W[22] + L0 * s0[0], W[23] + L0 * s0[1])
p_minus = p[0] - 1j * p[1]
r_minus = s0[0] - 1j * s0[1]
tau_a = -p_minus / r_minus
sig_a = W[3] + 1j * W[4]
sig_b = W[9] + 1j * W[10]
bare = (p[0] + (h + D) * s0[0], p[1] + (h + D) * s0[1])
alpha = mp.mpf("0.9")
print("predicted (+,-):", mp.nstr(-sig_b * (h + D - tau_a), 12))
print("predicted (-,+):", mp.nstr(-sig_a * (h + D - tau_a), 12))
for T in (15, 25, 35):
    th = [alpha - 1j * T, mp.mpf(0), mp.mpf(0)]
    zeta = mp.exp(1j * th[0])
    out = []
    for a, b in (("+", "-"), ("-", "+"), ("-", "-")):
        y = spot_angles(W, th, [a, b, "p", "p", "p", "p"])
        out.append(mp.nstr((y[0] + 1j * y[1]) / zeta, 12))
    y = spot_angles(W, th, ["+", "+", "p", "p", "p", "p"])
    err = max(abs(y[0] - bare[0]), abs(y[1] - bare[1]))
    print(f"T = {T}:  (+,-) {out[0]}   (-,+) {out[1]}   (-,-) {out[2]}   |(+,+) - bare beam| {mp.nstr(err, 3)}")
