#!/usr/bin/env python3
"""Figures for slides.tex: epicycles.pdf and lattice_spectrum.pdf.
Run from repo root: python paper/slide_figures.py"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import product as iproduct

from risley_lattice import vec2pat, battery_cases

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')

# Okabe-Ito, colorblind-safe; arms also carry direct text labels
C_ARM = ['#0072B2', '#E69F00', '#009E73']
C_LINE = '#0072B2'
C_GEN = '#D55E00'
C_TRACE = '#c8c8c8'
INK = '#333333'

tc = battery_cases()[0]
N = tc[:3]                      # real case-1 speeds, signed

# ------------------------------------------------------- epicycles.pdf
# conceptual: three arms with the real speeds, stylized lengths
a = np.array([3.0, 1.6, 0.9])
t = np.linspace(0, 10, 6000)
z = sum(aj * np.exp(2j * np.pi * Nj * t) for aj, Nj in zip(a, N))
t0 = 2.35
joints = [0j]
for aj, Nj in zip(a, N):
    joints.append(joints[-1] + aj * np.exp(2j * np.pi * Nj * t0))

fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.plot(z.real, z.imag, lw=0.5, color=C_TRACE, zorder=1)
for i in range(3):
    c0, c1 = joints[i], joints[i + 1]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(c0.real + a[i] * np.cos(th), c0.imag + a[i] * np.sin(th),
            ls=':', lw=0.8, color='#999999', zorder=2)
    ax.plot([c0.real, c1.real], [c0.imag, c1.imag], lw=2.4,
            color=C_ARM[i], solid_capstyle='round', zorder=4)
    ax.plot(c0.real, c0.imag, 'o', ms=4, color=C_ARM[i], zorder=5)
    mid = 0.5 * (c0 + c1)
    off = 0.55 * np.exp(1j * (np.angle(c1 - c0) + np.pi / 2))
    ax.text(mid.real + off.real, mid.imag + off.imag,
            f'$N_{i+1}$', color=C_ARM[i], fontsize=12,
            ha='center', va='center', zorder=6)
ax.plot(joints[-1].real, joints[-1].imag, 'o', ms=7, color=INK, zorder=6)
ax.text(joints[-1].real + 0.35, joints[-1].imag + 0.35, 'spot',
        color=INK, fontsize=10, zorder=6)
ax.set_aspect('equal')
ax.axis('off')
fig.tight_layout(pad=0.2)
fig.savefig(os.path.join(OUT, 'epicycles.pdf'))
plt.close(fig)
print('epicycles.pdf written')

# ------------------------------------------------- lattice_spectrum.pdf
pat = vec2pat(tc)
zsig = pat[:, 0] + 1j * pat[:, 1]
zsig = zsig - zsig.mean()
M = len(zsig)
w = np.hanning(M)
PAD = 16
Z = np.fft.fftshift(np.fft.fft(zsig * w, M * PAD))
f = np.fft.fftshift(np.fft.fftfreq(M * PAD, d=10.0 / M))
mag = np.abs(Z) / np.max(np.abs(Z))

# lattice frequencies |k|_1 <= 3 inside Nyquist, matched to peaks
combos = {}
for k in iproduct(range(-3, 4), repeat=3):
    o = sum(abs(x) for x in k)
    if o == 0 or o > 3:
        continue
    fk = float(np.dot(k, N))
    if abs(fk) > 9.5:
        continue
    combos[k] = fk

def label_of(k):
    parts = []
    for i, ki in enumerate(k):
        if ki == 0:
            continue
        s = '+' if ki > 0 and parts else ('-' if ki < 0 else '')
        m = abs(ki)
        parts.append(f"{s}{'' if m == 1 else m}N_{i+1}")
        if ki < 0 and s == '':
            parts[-1] = '-' + parts[-1].lstrip('-')
    return '$' + ''.join(parts) + '$'

def peak_amp(fk):
    i = int(np.argmin(np.abs(f - fk)))
    lo, hi = max(i - 40, 0), min(i + 40, len(mag))
    return float(np.max(mag[lo:hi]))

fig, ax = plt.subplots(figsize=(7.6, 3.4))
ax.semilogy(f, np.maximum(mag, 1e-6), lw=0.7, color=C_LINE)
gens = [tuple(np.eye(3, dtype=int)[i]) for i in range(3)]
for i, g in enumerate(gens):
    fk = combos[g]
    amp = peak_amp(fk)
    ax.plot(fk, amp * 1.5, 'v', ms=7, color=C_GEN)
    ax.text(fk, amp * 3.2, f'$N_{i+1}$', ha='center', fontsize=11,
            color=C_GEN)
# a few strong, well-separated non-generator lattice lines, annotated
others = [(peak_amp(fk), k, fk) for k, fk in combos.items()
          if k not in gens]
others.sort(reverse=True)
seen_f = [combos[g] for g in gens]
n_lab = 0
for amp, k, fk in others:
    if n_lab >= 3 or amp < 3e-3:
        break
    if any(abs(fk - sf) < 0.9 for sf in seen_f):
        continue
    seen_f.append(fk)
    lift = 12 if n_lab % 2 == 0 else 40
    n_lab += 1
    ax.annotate(label_of(k), xy=(fk, amp), xytext=(fk, amp * lift),
                ha='center', fontsize=9, color=INK,
                arrowprops=dict(arrowstyle='-', lw=0.6,
                                color='#888888'))
ax.set_xlabel('signed frequency (Hz)', fontsize=10)
ax.set_ylabel('$|\\hat z|$ (relative)', fontsize=10)
ax.set_xlim(-10, 10)
ax.set_ylim(1e-5, 30)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.tick_params(labelsize=9)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, 'lattice_spectrum.pdf'))
plt.close(fig)
print('lattice_spectrum.pdf written')
print('speeds used:', np.round(N, 3))
