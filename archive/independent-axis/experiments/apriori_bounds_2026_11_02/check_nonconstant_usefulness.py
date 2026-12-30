"""One prescribed analytic-family arithmetic control, not a case campaign.

The fixed rational charts are a=1/16, p=0, h=1/32, n=3/2, d=200.
Exact rational rotors and 256-bit radical enclosures produce the binary64
observation fixture, with storage error accounted for. The solver receives
only those observations and the noise allowance, never the construction.
No runtime module is modified; no parameter search or inverse fit is run.
"""
import argparse
from contextlib import ExitStack
from fractions import Fraction as F
import hashlib
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.observation_ambiguity_bound import (
    certify_one_active_regime, observation_ambiguity_bound)
from risley_lattice.constant_scan_bound import constant_scan_bound
from risley_lattice import bound_first


def pair(value):
    return [value.numerator,value.denominator]


def write_new(path,value):
    with path.open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-directory',type=Path,required=True)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True,exist_ok=False)
    checks = {}

    def check(name,condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    source_names = ('risley_lattice/observation_ambiguity_bound.py',
        'risley_lattice/constant_scan_bound.py','risley_lattice/bound_first.py',
        'risley_lattice/validated_arithmetic.py','risley_lattice/exact_prior.py',
        'experiments/apriori_bounds_2026_11_02/check_nonconstant_usefulness.py')
    sources = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names}

    with ExitStack() as blocked:
        blocked.enter_context(patch('subprocess.Popen',side_effect=AssertionError('Unexpected worker')))
        for module,name in (
                ('risley_lattice.fmodel','forward_point'),
                ('risley_lattice.fmodel','forward_iv'),
                ('risley_lattice.fmodel','forward_iv2'),
                ('risley_lattice.decision_clock','forward_point_ideal'),
                ('risley_lattice.noise_regime','forward_point_ideal'),
                ('risley_lattice.recoverability_backend','solve_smt2'),
                ('risley_lattice.recover','recover18'),
                ('risley_lattice.solve','solve18'),
                ('risley_lattice.bound_first','completed_cover_bound'),
                ('risley_lattice.bound_first','certify_ambiguity_regime')):
            blocked.enter_context(patch.object(importlib.import_module(module),name,
                side_effect=AssertionError('Unexpected general model, supplied pair, inverse, or saved cover call')))
        opt = importlib.import_module('scipy.optimize')
        for name in ('least_squares','minimize','differential_evolution'):
            blocked.enter_context(patch.object(opt,name,side_effect=AssertionError('Unexpected optimizer')))

        # This one construction was prescribed before any evaluation. Exact
        # rational rotors avoid propagation uncertainty in fixture generation.
        a,h,n,d = F(1,16),F(1,32),F(3,2),F(200)
        c,s = (1-h*h)/(1+h*h),2*h/(1+h*h)
        radial = 1+a*a
        u,w = a,F(0)
        context = DyadicContext(256)
        positions, enclosures = [], []
        stored_error = F(0)
        minimum_e2 = F(1)
        for k in range(200):
            check('exact_rotor_norm_'+str(k),u*u+w*w == a*a)
            row, enclosed = [], []
            for v,other in ((u,w),(w,u)):
                e2 = radial-n*n*v*v
                minimum_e2 = min(minimum_e2,e2)
                if e2 <= 0:
                    raise AssertionError('Prescribed family left physical branch')
                q = context.interval(1+other*other).sqrt()
                e = context.interval(e2).sqrt()
                numerator = context.interval(v)*(n*q-e)
                denominator = context.interval(n*v*v)+q*e
                if denominator.lower <= 0:
                    raise AssertionError('Prescribed forward branch not enclosed')
                point = d*numerator/denominator
                represented = float(point.midpoint)
                exact_stored = F.from_float(represented)
                error = max(abs(point.lower-exact_stored),abs(point.upper-exact_stored))
                stored_error = max(stored_error,error)
                row.append(represented)
                enclosed.append([pair(point.lower),pair(point.upper)])
            positions.append(row);enclosures.append(enclosed)
            u,w = c*u-s*w,s*u+c*w

        noise = F(1,10**8)
        check('generation_and_storage_error_below_allowance',stored_error<noise)
        check('analytic_uniform_physical_margin',minimum_e2 >= 1-F(5,4)*a*a)
        check('record_is_nonconstant',len({tuple(row) for row in positions})>1)
        record = dict(model='independent_axis',clock='ideal_k_over_20',positions=positions,
            eta=1e-8,requested_eta_exact=pair(noise),tolerance_exact=pair(F(1,1000)),
            data_representation='stored binary64 observations')
        record_path = args.output_directory/'record.json'
        write_new(record_path,record)
        construction = dict(scope='Single prescribed analytic-family arithmetic fixture; not a fitted recovery case',
            exact_charts=dict(a=pair(a),p=[0,1],h=pair(h),n3=pair(n),d_W=pair(d)),
            inactive_wedges_zero=True,beam_and_source_zero=True,
            exact_rotation=dict(C=pair(c),S=pair(s)),sample_count=200,bits=256,
            all_rotor_norm_identities_exact=True,minimum_exit_radicand_exact=pair(minimum_e2),
            specialized_template_enclosures_exact=enclosures,
            binary64_record_error_upper_exact=pair(stored_error),
            parameters_not_passed_to_bound=True,general_forward_model_calls=0)
        write_new(args.output_directory/'construction.json',construction)

        # Read back exactly the public observation payload. No native chart,
        # generating parameter, interval template, or endpoint enters the APIs.
        observed = json.loads(record_path.read_text())['positions']
        proof = certify_one_active_regime(observed,bits=192)
        check('observation_only_dynamic_regime_certified',proof['status']=='CERTIFIED_AMBIGUITY_REGIME')
        upper = F(*proof['eta_upper_exact'])
        check('dynamic_ceiling_below_1e_minus_8',0<upper<noise)
        check('all200_checked_and_400_template_evaluations',proof['all_supplied_samples_used']
            and proof['sample_count']==200 and proof['closed_form_template_coordinate_evaluations']==400)
        constant = constant_scan_bound(observed,noise)
        constant_upper = F(*constant['eta_min_exact'])
        check('constant_scan_threshold_above_one',constant_upper>1)
        check('constant_scan_cannot_issue_no_at_1e_minus_8',constant['status']=='OUTSIDE_CERTIFIED_REGIME')
        full = bound_first.bound_first18(observed,eta=noise,tolerance=F(1,1000))
        check('full18_observation_only_entry_returns_no',full['status']=='NOT_RECOVERABLE'
            and full['can_recover'] is False and full['parameters'] is None)
        check('full18_no_uses_new_dynamic_bound',full['reason']==
            'nonconstant_scan_bound_proves_indistinguishable_original_prior_systems')
        check('original_prior_and_all18_retained',full['unknown_coordinates']==18
            and full['ambiguity_evidence']['original_full_prior']
            and not full['ambiguity_evidence']['added_prior_assumptions'])
        check('no_reconstruction_or_search',not full['search_launched'] and not full['truth_input_used']
            and not full['ambiguity_evidence']['candidate_or_truth_input_used'])
        check('public_and_direct_proofs_agree',full['ambiguity_evidence']==proof)
        boundary = observation_ambiguity_bound(observed,eta=upper,bits=192)
        below = observation_ambiguity_bound(observed,eta=upper-F(1,10**100),bits=192)
        check('direct_closed_threshold_is_no',boundary['status']=='NOT_RECOVERABLE')
        check('direct_just_below_is_unresolved_not_yes',below['status']=='UNRESOLVED'
            and below['can_recover'] is None and not below['positive_recovery_claim'])

    fresh = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names}
    check('runtime_and_test_sources_unchanged',fresh==sources)
    write_new(args.output_directory/'dynamic_regime.json',proof)
    write_new(args.output_directory/'constant_regime.json',constant)
    write_new(args.output_directory/'bound_first_decision.json',full)
    summary = dict(status='PASS',check_count=len(checks),checks=checks,
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),source_hashes=sources,
        scope='One fixed prescribed analytic-family arithmetic validation; demonstrates new NO bound beyond constant scans',
        generated_record_error_upper_exact=pair(stored_error),dynamic_eta_upper_exact=pair(upper),
        dynamic_eta_upper_display=float(upper),constant_eta_upper_exact=pair(constant_upper),
        constant_eta_upper_display=float(constant_upper),requested_eta_exact=pair(noise),
        full18_status=full['status'],at_computed_threshold=boundary['status'],
        just_below_computed_threshold=below['status'],all18_unknown=True,original_prior_preserved=True,
        numerical_optimizer_calls=0,SMT_calls=0,general_forward_model_calls=0,
        prescribed_analytic_family_constructions=1,case_search=False,positive_recovery_claim=False)
    write_new(args.output_directory/'controls.json',summary)
    print(json.dumps({key:summary[key] for key in ('status','check_count','dynamic_eta_upper_display',
        'constant_eta_upper_display','full18_status','at_computed_threshold','just_below_computed_threshold')},indent=2))


if __name__=='__main__':
    main()
