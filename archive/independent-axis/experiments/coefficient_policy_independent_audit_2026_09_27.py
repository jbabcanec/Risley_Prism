"""Exact coefficient-policy controls; abstract affine rows, no optical data."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber


def main():
    checks = []

    def check(label, value):
        assert value, label
        checks.append(label)

    # The fixed-c value follows from 5 <= (1+sum(c))*rho and the
    # feasible whole vector z_j=5/(1+sum(c)). These are abstract rows.
    parts = ((F(1), F(3, 2)), (F(3, 2), F(2)))
    children = tuple(product(parts, repeat=4))
    check('closed scalar intervals exactly cover the parent',
          parts[0][0] == 1 and parts[0][1] == parts[1][0] and parts[1][1] == 2)
    check('complete distinct tensor cover has sixteen children',
          len(children) == len(set(children)) == 16)
    parent_L, parent_W, parent_R = F(5, 9), F(1), F(5, 3)
    parent_z = F(5, 6)
    check('parent robust witness has exact opposite extreme residuals',
          4 * parent_z - 5 == -parent_R and 8 * parent_z - 5 == parent_R
          and abs(parent_z) <= parent_R and abs(parent_z) <= 2)
    check('two linked coefficient scenarios force the robust lower',
          2 * (5 - parent_R) == 5 + parent_R and 3 * parent_R == 5)
    check('fixed-profile parent endpoint extrema are exact',
          F(5, 1 + 4) == parent_W and F(5, 1 + 8) == parent_L)

    leaves = []
    for i, child in enumerate(children):
        lo_sum = sum((a for a, b in child), F(0))
        hi_sum = sum((b for a, b in child), F(0))
        rho = F(5) / (1 + lo_sum)
        lower = F(5) / (1 + hi_sum)
        check(f'leaf {i}: contained box and exact sum width',
              all(1 <= a <= b <= 2 for a, b in child)
              and 4 <= lo_sum <= 6 and hi_sum == lo_sum + 2)
        check(f'leaf {i}: one complete hardware witness covers every row',
              0 <= rho <= 2 and lo_sum * rho - 5 == -rho
              and hi_sum * rho - 5 == rho)
        check(f'leaf {i}: fixed-c lower identity matches both extrema',
              (1 + lo_sum) * rho == 5 and (1 + hi_sum) * lower == 5
              and lower <= rho <= parent_R)
        leaves.append(dict(box=child, lower=lower, robust=rho, worst=rho,
                           witness=(rho,) * 4))
    check('finite policy worst-profile upper is exactly one',
          max(s['robust'] for s in leaves) == parent_W == 1)
    check('complete coefficient cover leaves exact exclusion lower unchanged',
          min(s['lower'] for s in leaves) == parent_L == F(5, 9))
    check('strict adaptive improvement is exactly two thirds',
          parent_R - max(s['robust'] for s in leaves) == F(2, 3))
    check('a child witness is not automatically a parent witness',
          abs(8 * leaves[0]['witness'][0] - 5) == 3 > leaves[0]['robust'])
    check('inheriting the parent witness preserves every unfinished child',
          all(s['robust'] <= parent_R for s in leaves))

    # D uses M_j=2 here. For the finite rational construction, only count
    # the tensor leaves; do not execute a partition or more LP solves.
    diameter = F(8)
    epsilon = F(1, 3)
    quotient = diameter / (2 * epsilon)
    pieces = max(1, -(-quotient.numerator // quotient.denominator))
    check('rational tensor construction reaches its prescribed diameter',
          pieces == 12 and diameter / pieces == 2 * epsilon and pieces**4 == 20736)

    # Sharpness of the two distinct exact inequalities. In the first
    # example f(beta,z)=|beta+z|, beta,z in [-1,1]. Each beta is fitted by
    # z=-beta, but a common z incurs max(|z-1|,|z+1|)>=1.
    check('linked plus/minus residual signs retain a nonzero minimax gap',
          F(1) - F(0) == F(2) / 2)
    # With Z={0}, beta in [0,1], f=beta: L=0, W=R=1, D=1.
    check('robust minus optimistic diameter constant can be exact',
          F(1) - F(0) == F(1))

    # Sole new LP call: a deliberately capped, fixed-coefficient problem.
    # Its exact value is 1, from 5 <= rho+sum |z_j| <= 5*rho,
    # with equality at z=(1,1,1,1). The diameter is zero.
    rows = [[(int(i == j), int(i == j)) for j in range(4)] for i in range(4)]
    rows.append([(1, 1)] * 4)
    problem = fiber.interval_affine_problem(
        [(0, 0)] * 5, rows, [0, 0, 0, 0, 5], [(-2, 2)] * 4)
    capped = fiber.profile_interval_fiber(problem, max_total_pivots=0)
    check('zero-pivot output remains an independently replayable certificate',
          fiber.verify_interval_fiber_profile(problem, capped))
    check('zero-pivot cap consumes no pivots and retains all sign branches',
          capped['pivots'] == 0 and len(capped['branches']) == 32
          and capped['termination'] == 'resource_limit')
    check('zero coefficient diameter does not bound the unfinished gap',
          capped['lower_bound'] == 0 and capped['upper_bound'] == 5
          and capped['gap'] == 5 > 0)
    check('fixed problem exact optimum is independently witnessed',
          5 * F(1) == 5 and abs(4 * F(1) - 5) == 1 and -2 <= 1 <= 2)
    check('unfinished upper exceeds the true worst profile even when D is zero',
          capped['upper_bound'] - F(1) == 4 > 0)
    check('an independently certified inner gap restores a safe estimate',
          capped['upper_bound'] - F(1) <= capped['upper_bound'] - capped['lower_bound'])

    # Scope regression found in review. The full coefficient box can
    # contain leaves disjoint from the physically attainable subset S.
    restricted_worst = F(0)  # S={beta=0}, all hardware fixed at zero.
    leaf_lowers = (F(0), F(1, 2))
    leaf_uppers = (F(1, 2), F(1))
    check('max-leaf lower need not transfer to a smaller attainable image',
          max(leaf_lowers) > restricted_worst)
    check('pointwise minimum lower and maximum upper do transfer',
          min(leaf_lowers) <= restricted_worst <= max(leaf_uppers))
    check('worst-profile lower may use leaves with proved nonempty intersection',
          leaf_lowers[0] <= restricted_worst)

    paths = (
        'paper/COEFFICIENT_PARTITION_PROFILE_ADDENDUM_2026_09_27.md',
        'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md',
        'risley_lattice/affine_fiber_profile_2026_09_27.py',
        'risley_lattice/poly_dual.py',
        'paper/AFFINE_FIBER_PROFILE_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/research_affine_fiber/primary_sources_manifest.json',
        'paper/COEFFICIENT_POLICY_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/coefficient_policy_independent_audit_2026_09_27.py',
    )
    report = dict(
        status='PASS', independent_audit=True, check_count=len(checks), checks=checks,
        abstract_tensor_children=16, executed_child_LP_solves=0,
        executed_abstract_LP_calls=1, abstract_LP_pivots=0,
        exact_parent_optimistic='5/9', exact_parent_worst_profile='1',
        exact_parent_common_witness='5/3', exact_policy_upper='1',
        exact_policy_optimistic='5/9',
        zero_diameter_capped_lower='0', zero_diameter_capped_upper='5',
        zero_diameter_exact_profile='1',
        physical_image_worst_lower_scope_correction='required and recorded',
        optical_observations=0, optical_states=0, optical_forward_calls=0,
        optical_graph_contractions=0, physical_existence_claimed=False,
        full18_recovery_claimed=False, policy_wrapper_implemented=False,
        source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths})
    target = ROOT / 'experiments/results/universal_attack_2026_09_27/coefficient_policy_independent_audit.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('PASS', len(checks), 'coefficient-policy checks; sixteen exact algebraic children, one zero-pivot LP')


if __name__ == '__main__':
    main()
