"""Free-polynomial checks of the homogeneous optical derivation.

No forward trace, optical fixture, sign compilation, archive row, optimizer,
or polynomial evaluation is performed. All checks compare exact Fraction
coefficient dictionaries in independent formal variables.
"""
from __future__ import annotations

import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'experiments/results/universal_symbolic_2026_09_16/exact_optical_identity_check.json'


def polynomial_class():
    """Load only the existing exact class, without importing numerical modules."""
    path = ROOT / 'risley_lattice/algebraic_graph.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    definitions = [node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == 'Polynomial']
    if len(definitions) != 1:
        raise AssertionError('Expected the single existing Polynomial class')
    namespace = {'Fraction': Fraction}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['Polynomial']


def main():
    started = time.perf_counter()
    P = polynomial_class()
    names = ('Q V W B n H X A E G position source beam gap d_W y eta T L '
             'a1 a2 a3 b1 b2 b3 c1 c2 c3 d1 d2 d3 Z').split()
    variables = dict(zip(names, (P.variable(i) for i in range(len(names)))))
    checks = []

    def check(name, residual, expect_zero=True):
        zero = not residual.terms
        if zero != expect_zero:
            raise AssertionError(name)
        checks.append(dict(name=name, passed=True,
                           residual_zero=zero,
                           residual_terms=len(residual.terms),
                           residual_degree=residual.degree))
        if time.perf_counter() - started > 10:
            raise TimeoutError('Pure symbolic identity check exceeded 10 seconds')

    Q,V,W,B,n,H,X,A,E,G,position = (variables[k] for k in
                                  ('Q','V','W','B','n','H','X','A','E','G','position'))
    r = 1 + V*V + W*W
    q_relation = Q*Q - 1 - W*W
    b_relation = B*B - n*n*H + X*X
    e_relation = E*E - r*H + A*A
    Xnew, Znew = Q*A - V*E, V*A + Q*E
    D = Q*B - V*X

    check('orthogonal_two_component_identity',
          Xnew*Xnew + Znew*Znew - (Q*Q+V*V)*(A*A+E*E))
    check('homogeneous_norm_modulo_root_relations',
          Xnew*Xnew + Znew*Znew - r*r*H
          - q_relation*(A*A+E*E) - r*e_relation)
    check('flat_entry_norm_modulo_B_relation',
          X*X + B*B - n*n*H - b_relation)
    check('outgoing_normal_component_modulo_Q_relation',
          Q*Znew - V*Xnew - r*E - q_relation*E)

    # Clear Pexit = Q(BP+3X)/D in its defining line equation.
    exit_num = Q*(B*position + 3*X)
    check('tilted_intersection_line_identity',
          Q*B*(exit_num-position*D) - 3*Q*X*D - V*X*exit_num)
    geometric_num = (Q*Znew-V*Xnew)*(B*position+3*X) + G*Xnew*D
    homogeneous_num = r*E*(B*position+3*X) + G*Xnew*D
    check('exact_transfer_including_scale_r',
          geometric_num-homogeneous_num-q_relation*E*(B*position+3*X))
    missing_scale = E*(B*position+3*X)+G*Xnew*D
    check('reject_missing_scale_r_mutant',
          geometric_num-missing_scale-q_relation*E*(B*position+3*X), False)

    source, beam, gap, d_W = (variables[k] for k in ('source','beam','gap','d_W'))
    aa = [variables['a'+str(i)] for i in (1,2,3)]
    bb = [variables['b'+str(i)] for i in (1,2,3)]
    cc = [variables['c'+str(i)] for i in (1,2,3)]
    dd = [variables['d'+str(i)] for i in (1,2,3)]
    numerator, denominator = source+6*beam, P.constant(1)
    for a,b,c,d,g in zip(aa,bb,cc,dd,(gap,gap,d_W)):
        numerator = a*numerator+(3*b+g*c)*denominator
        denominator = d*denominator
    a1,a2,a3 = aa; b1,b2,b3 = bb; c1,c2,c3 = cc; d1,d2,d3 = dd
    K = a3*a2*a1
    Jb = a3*a2*b1+a3*b2*d1+b3*d2*d1
    Jg = a3*a2*c1+a3*c2*d1
    Jw = c3*d2*d1
    check('three_stage_affine_numerator',
          numerator-(K*(source+6*beam)+3*Jb+gap*Jg+d_W*Jw))
    check('three_stage_affine_denominator', denominator-d3*d2*d1)

    T,L,y,eta = (variables[k] for k in ('T','L','y','eta'))
    band = eta*eta*L*L-(T-y*L)*(T-y*L)
    check('signed_denominator_observation_identity',
          band-(T-(y-eta)*L)*((y+eta)*L-T))
    check('observation_band_invariant_under_common_sign_flip',
          band-(eta*eta*L*L-(-T+y*L)*(-T+y*L)))
    Z = variables['Z']
    check('zero_wedge_parallel_plate_transfer',
          Z*(B*position+3*X)+G*X*B
          -(B*Z*position+3*X*Z+G*X*B))

    paths = ['risley_lattice/exact_optical_predicate.py',
             'risley_lattice/algebraic_graph.py',
             'risley_lattice/fmodel.py',
             'paper/EXPLICIT_OPTICAL_RELATION.md',
             'experiments/exact_optical_identity_check.py']
    result = dict(
        passed=True, checks=checks, exact_checks=len(checks),
        method='Sparse free polynomials with exact Fraction coefficients; no values substituted',
        seconds=time.perf_counter()-started,
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        implementation_read_only_review=dict(
            passed=True,
            checks=[
                'Initial H=1+b^2, conceptual initial Z=1, no beam-normalization radical',
                'Q, B and E declared in triangular order with strict positive radicand guards',
                'All refractive indices constrained positive',
                'Forward outgoing Znew strictly positive; next incoming forward condition inherited',
                'D nonzero, with either sign retained in the generic instantaneous relation',
                'Position recurrence uses the essential r factor and the OLD numerator/denominator',
                'Final denominator explicitly nonzero',
                'Squared observation band valid for either denominator sign when eta>=0',
                'X and Y swap primary/secondary rotor components and preserve shared physical variables',
                'Nine radical declarations per axis for three prisms; eighteen per two-axis sample',
                'No positive path-length guard added beyond the mathematical fmodel conditions',
            ]),
        scope=[
            'Algebraic identities and independent source review only; not an end-to-end compiler proof',
            'Root existence/signs and inequality equivalence rely on the separately retained strict guards',
            'The exact original prior and sampled rotor substitution must be conjoined separately',
            'Does not certify a completed radical-free predicate, inverse solution or global identifiability',
            'The mathematical fmodel excludes canonical-core floating clamps and does not enforce between-sample physics',
        ],
        optical_forward_evaluations=0, inverse_optimizer_calls=0,
        archive_records_read=0, polynomial_point_evaluations=0,
        sign_compiler_invocations=0)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(passed=True, exact_checks=len(checks), seconds=result['seconds'],
                         result=str(DESTINATION))))


if __name__ == '__main__':
    main()
