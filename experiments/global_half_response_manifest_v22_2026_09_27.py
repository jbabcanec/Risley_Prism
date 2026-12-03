"""Exclusive v22 snapshot, with immutable-history and explicit scope checks.

Do not run until the root agent declares the living logs final. This script
only reads evidence and writes its one new snapshot; it
does not execute any optical, rotor, control or research acquisition API.
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS = BASE/'output_conditioned_transport_manifest_v21.json'
PREVIOUS_SHA = '8c081a3179fea4a3c6041bd93f253b08f3ee932c7a0ab753c2c465c5768f8c8b'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
REPORTS = (
    'global_half_margin_path_v22.json',
    'global_half_margin_path_independent_audit_v22.json',
    'global_half_row_transport_v22.json',
    'global_half_row_transport_independent_audit_v22.json',
    'phase_free_graph_energy_v22.json',
    'phase_free_graph_energy_independent_audit_v22.json',
    'gain_cone_shadow_limitation_v22.json',
    'gain_cone_shadow_independent_audit_v22.json',
)
EXPECTED_COUNTS = (94, 37, 64, 64, 50, 45, 47, 35)
QUOTIENT_REPORTS = set(REPORTS[6:])
REQUIRED_ZERO = {
    'optical_states', 'optical_records', 'optical_expression_evaluations',
    'optical_derivative_boxes', 'optical_forward_calls',
    'physical_rotor_numerical_evaluations',
}
OBSERVATION_COUNTERS = {'observations_instantiated', 'optical_observations_instantiated'}
COUNTERS = REQUIRED_ZERO | {
    'optical_numerical_evaluations', 'observations_instantiated',
    'optical_observations_instantiated', 'physical_rotor_evaluations',
    'rotor_expression_evaluations', 'actual_optical_evaluations',
    'actual_rotor_evaluations', 'optical_rotor_evaluations',
    'optical_contractor_calls',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate JSON key: '+key)
            result[key] = value
        return result
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def canonical(path):
    require(type(path) is str and bool(path), 'Nonstring or empty path')
    return path.replace('\\', '/')


def validate_semantics(loaded):
    path, path_audit, rows, row_audit, graph, graph_audit, quotient, quotient_audit = (
        loaded[name] for name in REPORTS)
    require(path['path_multiplier'] == '1525/1308'
            and path['global_linear_caps'] == ['57/2', '18', '6']
            and path['both_half_margin_endpoints_required'] is True
            and path['small_tube_required'] is False
            and path['raw_segment_convexity_proved'] is False
            and path['physical_rotor_path_claimed'] is False
            and path['all18_native_unknowns_retained'] is True,
            'Global half-margin path scope')
    require(path_audit['independent_inverse_rotation_derivation'] is True
            and path_audit['all_generic_crossings_exact'] is True
            and path_audit['both_half_margin_endpoints_required'] is True
            and path_audit['small_tube_required'] is False
            and path_audit['global_pair_upper'] == path['global_linear_caps']
            and type(path_audit['defects_found']) is int
            and path_audit['defects_found'] == 0,
            'Independent global-half path scope')
    require(rows['half_response_upper'] == ['18', '11', '6']
            and rows['global_pair_upper'] == path['global_linear_caps']
            and rows['clip_coupling'] == path['path_multiplier']
            and rows['exact_half_response_upper'] == [
                '205774584103/12042240000', '3942968513/376320000', '13189539/2293760']
            and rows['return_dependencies_only_individual_speed'] is True
            and rows['original_all18_source_preserved'] is True
            and rows['numerical_source_wrappers_executed'] is False,
            'Half-response and source-transport scope')
    require(row_audit['no_defect_found'] is True
            and row_audit['actual_source_numeric_API_executed'] is False,
            'Independent source-transport audit scope')
    require(graph['global_pair_caps'] == path['global_linear_caps']
            and graph['exact_near_return_physical_upper'] == '429/500'
            and graph['graph_shared_noise'] is True
            and graph['phase_independent_conditional_bound'] is True
            and graph['circular_relaxation_completeness_claimed'] is False
            and graph['source_binding_verified'] is False,
            'Phase-free generic graph scope')
    require(graph_audit['both_axes_required'] is True
            and graph_audit['one_original_noise_record_verified'] is True
            and graph_audit['generic_source_provenance_verified'] is False
            and graph_audit['source_binding_verified'] is False,
            'Independent graph scope')
    require(type(quotient['universal_local_relaxation_fiber_dimension']) is int
            and quotient['universal_local_relaxation_fiber_dimension'] == 6
            and type(quotient['special_constant_gain_shadow_fiber_dimension']) is int
            and quotient['special_constant_gain_shadow_fiber_dimension'] == 7
            and quotient['arbitrary_formal_record_invariance'] is True
            and quotient['zero_noise_included'] is True
            and quotient['exact_physical_baseline_retained'] is True
            and quotient['all_wedges_and_speeds_may_be_nonzero'] is True
            and quotient['rationally_independent_speeds_allowed'] is True
            and quotient['original_full_output_equations_factor_through_quotient'] is False
            and quotient['physical_ambiguity_proved'] is False
            and quotient['source_inspection_only'] is True,
            'Necessary-relaxation quotient scope')
    require(type(quotient_audit['universal_relaxation_fiber_dimension']) is int
            and quotient_audit['universal_relaxation_fiber_dimension'] == 6
            and type(quotient_audit['special_shadow_fiber_dimension']) is int
            and quotient_audit['special_shadow_fiber_dimension'] == 7
            and quotient_audit['independent_formal_series_engine'] is True
            and quotient_audit['source_inspection_only'] is True
            and quotient_audit['physical_ambiguity_proved'] is False,
            'Independent quotient scope')


def main():
    output = BASE/'global_half_response_manifest_v22.json'
    if output.exists():
        raise FileExistsError('Frozen snapshot exists; use a new version')
    require(all(type(value) is int and value > 0 for value in EXPECTED_COUNTS),
            'Independent path report inventory is not finalized')
    require(sum(EXPECTED_COUNTS) == 436, 'Final v22 aggregate inventory changed')
    require(digest(PREVIOUS) == PREVIOUS_SHA, 'Frozen v21 changed')
    prior = read(PREVIOUS)
    snapshots = []
    for item in prior['prior_snapshots']:
        require(item['preserved'] is True and digest(ROOT/item['path']) == item['sha256'],
                'Prior snapshot changed: '+item['path'])
        snapshots.append(read(ROOT/item['path']))
    snapshots.append(prior)
    require(len(snapshots) == 21, 'Expected twenty-one prior snapshots')
    revised = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = prior['carried_forward_prior_note_revision']
    require(revision == snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],
            'Historical note revision changed')
    old_sources, old_reports, spellings = {}, {}, set()
    for snapshot in snapshots:
        for spelling, expected in snapshot['files'].items():
            path = canonical(spelling)
            if path in LIVING:
                continue
            if path == revised:
                expected = revision['current_sha256']
            require(digest(ROOT/path) == expected, 'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path] == expected,
                    'Conflicting immutable source binding: '+path)
            old_sources[path] = expected
            spellings.add(spelling)
        for item in snapshot['reports']:
            path, expected = canonical(item['path']), item['sha256']
            require(digest(ROOT/path) == expected, 'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path] == expected,
                    'Conflicting immutable report binding: '+path)
            old_reports[path] = expected
    for key in ('frozen_five_degree_cover', 'frozen_v7_cover_driver'):
        item = prior[key]
        require(digest(ROOT/item['path']) == item['sha256'], 'Frozen cover/driver changed')

    files = set(LIVING) | {Path(__file__).relative_to(ROOT).as_posix()}
    loaded, reports, expectations = {}, [], []
    edges = nested = 0
    for name, expected_count in zip(REPORTS, EXPECTED_COUNTS):
        report_path = BASE/name
        report = read(report_path)
        require(report['status'] == 'PASS', 'Nonpassing report: '+name)
        count = report.get('check_count', report.get('checks'))
        inventory = report.get('check_names', report.get('checks'))
        require(type(count) is int and count == expected_count
                and type(inventory) is list and len(inventory) == count,
                'Wrong final check inventory: '+name)
        require(all(type(item) is str and item.strip() for item in inventory)
                and len(set(inventory)) == count, 'Invalid check names: '+name)
        sources = report.get('source_sha256', report.get('sources'))
        require(type(sources) is dict and bool(sources), 'Missing source bindings: '+name)
        for spelling, expected in sources.items():
            path = canonical(spelling)
            require(digest(ROOT/path) == expected, 'Stale source: '+name+' / '+path)
            files.add(path)
            expectations.append((name, path, expected))
            edges += 1
            nested += int(path.startswith('experiments/results/') and path.endswith('.json'))
        observation_fields = OBSERVATION_COUNTERS & set(report)
        require(bool(observation_fields), 'Missing required observation counter: '+name)
        required = REQUIRED_ZERO | observation_fields
        require(required <= set(report), 'Missing required execution counters: '+name)
        zero = {key: report[key] for key in COUNTERS if key in report}
        require(all(type(value) is int and value == 0 for value in zero.values()),
                'Execution counter type/value failure: '+name)
        missing_optical_claim = 'actual_optical_exclusion_proved' not in report
        if name in QUOTIENT_REPORTS:
            # Only these mathematical-obstruction reports allow this one field
            # to be absent. Missing execution counters never receive defaults.
            require(report.get('actual_optical_exclusion_proved', False) is False,
                    'Quotient optical-exclusion scope: '+name)
        else:
            require(report.get('actual_optical_exclusion_proved') is False,
                    'Optical-exclusion scope missing or true: '+name)
        require(report.get('full18_recovery_proved') is False, 'Full18 scope: '+name)
        require('physical_existence_proved' not in report
                or report['physical_existence_proved'] is False,
                'Physical-existence scope: '+name)
        reports.append(dict(path=report_path.relative_to(ROOT).as_posix(),
            sha256=digest(report_path), check_count=count,
            verified_source_bindings=sorted(sources),
            verified_required_zero_execution_fields=sorted(required),
            verified_zero_execution_fields=sorted(zero),
            missing_optical_exclusion_scope_explicitly_defaulted_false=missing_optical_claim))
        loaded[name] = report
    validate_semantics(loaded)
    bindings = {path: digest(ROOT/path) for path in sorted(files)}
    for name, path, expected in expectations:
        require(bindings[path] == expected, 'Source changed during snapshot: '+name+' / '+path)
    for item in reports:
        require(digest(ROOT/item['path']) == item['sha256'], 'Report changed during snapshot')
    # Prior research is preserved through its already-verified immutable files.
    # Recheck history at the end as well; only the three named logs are mutable.
    for path, expected in old_sources.items():
        require(digest(ROOT/path) == expected, 'Frozen source changed during snapshot: '+path)
    for path, expected in old_reports.items():
        require(digest(ROOT/path) == expected, 'Frozen report changed during snapshot: '+path)
    require(digest(PREVIOUS) == PREVIOUS_SHA, 'Previous snapshot changed during generation')
    retained = {key: value for key, value in prior.items() if key.startswith('retained_')}
    snapshot = dict(
        date='2026-09-27', status='PASS', phase='global_half_response_and_phase_free_graph_constraints',
        prior_snapshots=prior['prior_snapshots']+[dict(
            path=PREVIOUS.relative_to(ROOT).as_posix(), sha256=PREVIOUS_SHA, preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],
        frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports, report_checks=sum(item['check_count'] for item in reports), files=bindings,
        verified_current_report_source_edges=edges, verified_nested_report_edges=nested,
        living_log_updates={path: dict(previous_sha256=prior['files'][path],
            current_sha256=bindings[path]) for path in sorted(LIVING)},
        primary_research=prior['primary_research'], additional_research=[],
        retained_v21_research=prior['additional_research'],
        retained_v21_convex_quarter_margins=prior['convex_quarter_margins'],
        retained_v21_output_affine_response=prior['output_affine_response'],
        retained_v21_endpoint_comparison=prior['endpoint_comparison'],
        angle_scope=prior['angle_scope'],
        global_half_path=dict(
            native_fifteen_degree_endpoints=True, both_original_half_margin_endpoints_required=True,
            small_tube_required=False, raw_segment_convexity_proved=False,
            physical_rotor_trajectory_claimed=False, all18_native_unknowns_retained=True,
            third_coordinate_clip_coupling='1525/1308',
            global_linear_response_upper=['57/2', '18', '6']),
        half_response_and_source_transport=dict(
            original_half_margin_derivative_upper=['18', '11', '6'],
            original_all18_source_preserved=True, symbolic_source_replay_verified=True,
            pair_source_nodes=loaded[REPORTS[2]]['pair_source_nodes'],
            phase_free_source_nodes=loaded[REPORTS[2]]['phase_free_source_nodes'],
            phase_free_source_samples=loaded[REPORTS[2]]['phase_free_source_samples'],
            return_dependencies_only_individual_speed=True,
            numerical_source_wrappers_executed=False),
        paired_axis_graph_energy=dict(
            phase_independent_circular_identity=True, both_axes_endpoint_half_qualification_required=True,
            one_original_noise_record=True, separate_axis_RMS_pooled_conservatively=True,
            actual_weighted_laplacian_psd_checked=True, common_product_vertices=16,
            generic_source_binding_verified=False, circular_relaxation_completeness_claimed=False,
            ordinary_speed_confinement_proved=False,
            conditional_matching_return_test=dict(
                original_sample_count=200, disjoint_pairs=100, paired_RMS_increment_lower='1',
                per_axis_RMS_upper='1/100000', simultaneous_turn_return_radius='1/20000',
                distance_upper='200', sine_amplitude_upper='13/50',
                physical_increment_upper='429/500', unknown_phases_eliminated=True,
                actual_record_or_return_band_evaluated=False)),
        necessary_relaxation_quotient=dict(
            universal_local_fiber_dimension=6, special_constant_gain_fiber_dimension=7,
            exact_physical_baseline_retained=True, arbitrary_formal_record_invariance=True,
            native_interior_regular_patch_required=True, nonzero_wedges_and_independent_speeds_allowed=True,
            physical_ambiguity_proved=False, original_full_output_equations_factor_through_quotient=False,
            calibrated_first_and_cubic_relations_credited_to_prior_work=True),
        optical_numerical_evaluations=0, physical_rotor_numerical_evaluations=0,
        observations_instantiated=0, actual_optical_exclusion_proved=False,
        full18_recovery_proved=False, useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False, T1_through_T10_statuses_unchanged=True,
        goal_completed=False, **retained)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(snapshot, handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(status='PASS', reports=len(reports), checks=snapshot['report_checks'],
        files=len(bindings), report_source_edges=edges, nested_report_edges=nested,
        preserved_snapshots=len(snapshots), preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources), preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(), sha256=digest(output))))


if __name__ == '__main__':
    main()
