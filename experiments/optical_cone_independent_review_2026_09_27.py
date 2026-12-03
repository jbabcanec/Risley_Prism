"""Compact independent proof/source review; no optical records or states."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

import sympy as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_cone_envelopes_2026_09_27 import (
    optical_ports, checked_port, support_cut, glass_corner_cuts, corner_cuts_for_cell)


def main():
    checks = []
    def check(label, result):
        assert result, label
        checks.append(label)
    w, x, y, c, s = S.symbols('w x y c s', real=True)
    check('exact Lorentz support identity', S.expand(w*w-(c*x+s*y)**2
        -(c*c+s*s)*(w*w-x*x-y*y)-(1-c*c-s*s)*w*w-(c*y-s*x)**2) == 0)
    n, vx, vn = S.symbols('n vx vn', real=True)
    f = S.sqrt(n*n-x*x)
    hessian = S.hessian(f, (n, x))
    check('exact glass-root Hessian factorization', all(S.simplify(v) == 0 for v in
        hessian + S.Matrix([[x*x, -n*x], [-n*x, n*n]])/f**3))
    vector = S.Matrix([vn, vx])
    check('Hessian quadratic form is a negative square',
          S.simplify((vector.T*hessian*vector)[0]+(x*vn-n*vx)**2/f**3) == 0)

    graph = build_reduced_transfer_graph(1)
    old_names = tuple(graph.variable_names)
    old_priors = tuple(graph.priors)
    old_bounds = dict(graph.rational_bounds)
    ports = optical_ports(graph)
    for kind in ('beam', 'air', 'glass', 'face'):
        port = next(p for p in ports if p['kind'] == kind)
        check('actual source identity sign: '+kind, checked_port(graph, port) is not None)
        check('rational support accepted: '+kind, support_cut(graph, port, (F(3, 5), F(4, 5))) is not None)
    glass = next(p for p in ports if p['kind'] == 'glass')
    check('directions outside the unit disk refused', support_cut(graph, glass, (1, 1)) is None)
    check('zero support direction accepted', support_cut(graph, glass, (0, 0)) is not None)
    nidx, xidx, bidx = (glass[key] for key in ('w', 'x', 'y'))
    nlo, nhi = old_bounds[nidx]
    xlo, xhi = old_bounds[xidx]
    for mode in ('rectangle', 'singleton_n', 'singleton_x', 'singleton_both'):
        cell = dict(old_bounds)
        if mode in ('singleton_n', 'singleton_both'):
            cell[nidx] = ((nlo+nhi)/2, (nlo+nhi)/2)
        if mode in ('singleton_x', 'singleton_both'):
            cell[xidx] = ((xlo+xhi)/2, (xlo+xhi)/2)
        cert = glass_corner_cuts(graph, glass, cell)
        check('nonempty lower planes: '+mode, cert is not None and bool(cert['constraints']))
        check('planes lie under all downward corners: '+mode, all(
            a*nv+b*xv+d <= z for a, b, d in cert['planes'] for nv, xv, z in cert['corners']))
        check('dyadic corner roots are downward: '+mode, all(
            z >= 0 and z*z <= nv*nv-xv*xv for nv, xv, z in cert['corners']))
    local = dict(old_bounds)
    local[nidx] = ((3*nlo+nhi)/4, (nlo+3*nhi)/4)
    local[xidx] = ((3*xlo+xhi)/4, (xlo+3*xhi)/4)
    cert = glass_corner_cuts(graph, glass, local)
    check('same-rectangle revalidation accepts', corner_cuts_for_cell(graph, local, cert) is not None)
    for j in (nidx, xidx):
        wider = dict(local)
        wider[j] = old_bounds[j]
        check('locality guards coordinate '+graph.variable_names[j], corner_cuts_for_cell(graph, wider, cert) is None)
    forged = deepcopy(cert)
    forged['planes'] = ((F(10**12), F(0), F(10**12)),)
    forged['constraints'] = ()
    rebuilt = corner_cuts_for_cell(graph, local, forged)
    check('claimed plane metadata is rebuilt, never trusted',
          rebuilt is not None and tuple(c.polynomial.terms for c in rebuilt) ==
          tuple(c.polynomial.terms for c in cert['constraints']))
    bad = deepcopy(graph)
    j = next(j for j, row in enumerate(bad.equalities) if row.label == glass['label'])
    row = bad.equalities[j]
    bad.equalities[j] = Constraint(row.label, row.polynomial+1, row.relation)
    check('changed actual root equation rejected on replay', corner_cuts_for_cell(bad, local, cert) is None)
    bad = deepcopy(graph)
    bad.rational_bounds[bidx] = (F(-1), old_bounds[bidx][1])
    check('negative glass-root branch cannot inherit lower planes', corner_cuts_for_cell(bad, local, cert) is None)
    check('source graph and all18 prior descriptors remain untouched',
          tuple(graph.variable_names) == old_names and tuple(graph.priors) == old_priors and
          graph.rational_bounds == old_bounds and len(graph.physical_names) == 18)

    paths = ('risley_lattice/optical_cone_envelopes_2026_09_27.py',
             'paper/OPTICAL_CONE_ENVELOPES_2026_09_27.md',
             'experiments/optical_cone_independent_review_2026_09_27.py',
             'paper/OPTICAL_CONE_INDEPENDENT_REVIEW_2026_09_27.md')
    report = dict(status='PASS', independent_review=True, check_count=len(checks), checks=checks,
        optical_records=0, optical_states=0, optical_forward_calls=0, optical_graph_contractions=0,
        theorem_basis='exact Lorentz identity and concavity on the right cone',
        full18_recovery_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target = ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_cone_independent_review.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'independent proof/source review checks')


if __name__ == '__main__':
    main()
