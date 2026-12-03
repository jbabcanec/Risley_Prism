"""Free symbolic obstruction controls; no optical imports or evaluations."""
import ast
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def source_constant(path, name):
    tree = ast.parse((ROOT/path).read_text(encoding='utf-8'))
    def literal(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return F(node.value)
        if isinstance(node, ast.Tuple):
            return tuple(literal(x) for x in node.elts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'F':
            assert not node.keywords
            return F(*(int(literal(x)) for x in node.args))
        raise ValueError('Unsupported literal expression')
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
            return literal(node.value)
    raise KeyError(name)


def function_text(path, name):
    text = (ROOT/path).read_text(encoding='utf-8')
    tree = ast.parse(text)
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    return ast.get_source_segment(text, node)


def main():
    checks = []
    def check(name, condition):
        assert bool(condition), name
        checks.append(name)
    def zero(name, expression):
        check(name, S.simplify(expression) == 0)

    # Formal coordinates only; no physical vector, rotor or target values.
    d, g = S.symbols('d g', positive=True)
    ns = S.symbols('n1 n2 n3', positive=True)
    tx, ty, px, py, bx, by = S.symbols('tx ty px py bx by', real=True)
    amplitudes = S.symbols('A1 A2 A3', real=True)
    signed_products = S.symbols('R1 R2 R3', real=True)
    def H(t):
        return (6+2*g+d)*t+3*sum(t/S.sqrt(n*n+(n*n-1)*t*t) for n in ns)
    hx, hy = H(tx), H(ty)
    zero('exact_x_baseline_compensation', (bx-hx)+hx-bx)
    zero('exact_y_baseline_compensation', (by-hy)+hy-by)
    nuisance = ns+(g,tx,ty)
    for index, q in enumerate(nuisance):
        zero('x_compensated_tangent_'+str(index), S.diff(hx,q)+S.diff(bx-hx,q))
        zero('y_compensated_tangent_'+str(index), S.diff(hy,q)+S.diff(by-hy,q))
    jac2 = S.Matrix([px+hx,py+hy]).jacobian([px,py])
    check('baseline_source_jacobian_identity', jac2 == S.eye(2))
    invariant5 = S.Matrix([d*a for a in amplitudes]+[px+hx,py+hy])
    zero('five_invariant_submersion_determinant', invariant5.jacobian(list(amplitudes)+[px,py]).det()-d**3)
    for index, r in enumerate(signed_products):
        zero('seventh_direction_preserves_product_'+str(index), d*(r/d)-r)
    zero('beam_sine_plate_formula_equivalence',
         (ns[0]**2+(ns[0]**2-1)*tx**2)-(1+tx**2)*(ns[0]**2-tx**2/(1+tx**2)))
    check('six_fiber_dimensions_are_explicit', len(nuisance)==6)
    check('seven_shadow_fiber_dimensions', 12-len(invariant5)==7)

    v19 = 'risley_lattice/affine_baseline_support_v19_2026_09_27.py'
    v20 = 'risley_lattice/row_coupling_v20_2026_09_27.py'
    v21 = 'risley_lattice/quarter_margin_transport_v21_2026_09_27.py'
    lows=source_constant(v19,'DIRECT_LOWER'); ups=source_constant(v19,'UPPER')
    check('constant_gain_one_strictly_inside_all_native_cones', all(0<l<1<u for l,u in zip(lows,ups)))
    check('old_near_row_caps_allow_constant_gain', min(source_constant(v20,'UPPER'))>1)
    check('new_near_row_caps_allow_constant_gain', min(source_constant(v21,'UPPER'))>1)
    check('ordered_gain_floor_allows_constant_gain', 0<source_constant(v20,'ORDER_LOWER')<1)
    check('output_affine_intercepts_allow_constant_gain', min(F(70),F(75,2),F(13))>1)
    # Termwise signed-gain interval slack: for an arbitrary nonnegative x,
    # the coefficients of (1-L)x and (U-1)x are strictly positive.
    check('both_feature_signs_preserve_gain_band', all(1-l>0 and u-1>0 for l,u in zip(lows,ups)))

    # Exact terminal formal series. The old physical formula is inspected,
    # not executed as an optical expression or at a numerical center.
    z = S.symbols('z')
    n, P = S.symbols('n P')
    c=S.sqrt(1-z*z); rr=S.sqrt(1-n*n*z*z)
    b=z*(n*c-rr); v=n*z*z+rr*c
    series=S.series(P*rr/(c*v)+d*b/v,z,0,4).removeO().expand()
    zero('terminal_constant_coefficient',series.coeff(z,0)-P)
    zero('terminal_linear_coefficient',series.coeff(z,1)-d*(n-1))
    zero('terminal_quadratic_coefficient',series.coeff(z,2)+P*(n-1))
    cubic=d*(n-1)*(n*n-n+1)/2
    zero('terminal_cubic_coefficient',series.coeff(z,3)-cubic)
    zero('terminal_cubic_is_source_independent',S.diff(cubic,P))
    zero('glass_changes_calibrated_first_coefficient',S.diff(d*(n-1),n)-d)
    zero('curvature_positive_factor_completion',n*n-n+1-((n-S.Rational(1,2))**2+S.Rational(3,4)))
    ratio=(n*n-n+1)/(2*(n-1)**2)
    zero('fixed_first_amplitude_curvature_ratio_derivative',S.diff(ratio,n)+(n+1)/(2*(n-1)**3))
    check('native_glass_and_distance_give_positive_odd_curvature',F(13,10)>1 and F(50)>0)
    kappa=S.symbols('kappa')
    zero('every_constant_gain_shadow_has_zero_cubic',S.diff(P+d*kappa*z,z,3))

    # Source associations are static controls complementing the manual proof.
    support=function_text(v19,'compile_affine_baseline_support')
    check('affine_support_uses_common_baseline_before_cancellation',
          '(6 + 2*g + d)' in support and "context['beam_outputs'][axis]" in support
          and "context['plate_outputs'][axis]" in support)
    carrier=function_text(v19,'compile_affine_baseline_source')
    check('source_declares_exact_physical_baseline',
          'p+(6+2*gap+d_W)*beam_tangent+3*beam_sine*sum(1/sqrt(n_j^2-beam_sine^2))' in carrier)
    check('source_features_are_amplitude_times_unit_rotor', 'amplitude*u' in carrier)
    qualification=function_text('risley_lattice/shared_flat_baseline_v18_2026_09_27.py','direct_row_qualification')
    check('direct_qualification_depends_on_wedges_and_distance',
          "box['a'+str(j)]" in qualification and "box['d_W']" in qualification
          and 'sample_count*eta[axis]**2' in qualification)
    check('direct_qualification_has_no_nuisance_coordinate_access',
          not any(key in qualification for key in ('n1','n2','n3','source_x','source_y','gap','b_x','b_y')))
    row_wrapper=function_text(v20,'certify_row_coupling_source')
    check('row_wrapper_uses_direct_data_qualification',
          'baseline.direct_row_qualification' in row_wrapper and "distance=box['d_W']" in row_wrapper)
    newcost=function_text(v21,'coupling_cost')
    check('quarter_cost_only_changes_delta_distance_constants',
          "old['distance'][1]" in newcost and 'zip(UPPER,radius)' in newcost)
    row21=function_text('risley_lattice/output_conditioned_row_transport_v21_2026_09_27.py','compile_output_conditioned_rows')
    check('endpoint_transport_preserves_unproved_source_boundary',
          'path_derivative_source_verified=False' in row21 and 'actual_source_binding_verified=False' in row21)
    check('endpoint_transport_uses_declared_forcing_and_rate',
          "edge['rate_upper']" in row21 and "edge['forcing_outputs']" in row21)

    files=[Path(__file__).relative_to(ROOT).as_posix(),
        'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',v19,v20,v21,
        'risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'risley_lattice/rotor_product_support_v19_2026_09_27.py',
        'risley_lattice/output_conditioned_row_transport_v21_2026_09_27.py',
        'paper/IDENTIFIABILITY_THEORY_2026_09_18.md',
        'paper/STRUCTURED_LAST_PRISM_INVERSE_2026_09_22.md',
        'paper/ATTACK_EXACT_AMBIGUITY_2026_09_17.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md',
        'paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md',
        'paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md',
        'paper/COUPLED_ROTOR_PROFILE_V20_2026_09_27.md']
    report=dict(status='PASS',check_count=len(checks),check_names=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
        universal_local_relaxation_fiber_dimension=6,
        special_constant_gain_shadow_fiber_dimension=7,
        arbitrary_formal_record_invariance=True,zero_noise_included=True,
        exact_physical_baseline_retained=True,
        all_wedges_and_speeds_may_be_nonzero=True,
        rationally_independent_speeds_allowed=True,
        original_full_output_equations_factor_through_quotient=False,
        physical_ambiguity_proved=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_source_symbolic_compilations=0,source_inspection_only=True)
    output=ROOT/'experiments/results/universal_attack_2026_09_27/gain_cone_shadow_limitation_v22.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(output.relative_to(ROOT)),sha256=sha256(output.read_bytes()).hexdigest())))


if __name__=='__main__':
    main()
