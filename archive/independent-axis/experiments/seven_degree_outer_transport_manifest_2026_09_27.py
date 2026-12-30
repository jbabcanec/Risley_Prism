"""Freeze v12 outer transport evidence, preserving all earlier snapshots.

Read-only hash replay followed by one exclusive-create JSON write. No optical
model, observation, numerical evaluator or contractor is imported or called.
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS = BASE/'seven_degree_sign_inverse_manifest_v11.json'
PREVIOUS_SHA = '3d1df0e1de1f4fcec97a4f1b11cc449673761f3b866a0b10c28ecbe18ce522ca'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
REPORTS = (
    'hardware_transport.json',
    'hardware_transport_independent_audit.json',
    'seven_degree_rotor_transport.json',
    'seven_degree_rotor_transport_independent_audit.json',
    'seven_degree_outer_profile_v12_control.json',
    'seven_degree_outer_profile_independent_audit.json',
    'full18_finite_record_research.json',
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, text):
    if not condition:
        raise ValueError(text)


def main():
    output = BASE/'seven_degree_outer_transport_manifest_v12.json'
    if output.exists():
        raise FileExistsError('Frozen snapshot already exists; use a new version')
    require(digest(PREVIOUS) == PREVIOUS_SHA, 'Frozen v11 snapshot changed')
    prior = read(PREVIOUS)
    snapshots = []
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path']) == entry['sha256'],
                'Prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots) == 11, 'Expected eleven earlier snapshots')
    revision = prior['carried_forward_prior_note_revision']
    revised_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    require(revision == snapshots[1]['explicitly_recorded_earlier_note_revision'][revised_note],
            'Historical source revision exception changed')
    old_sources, old_reports = {}, {}
    for snapshot in snapshots:
        for path, expected in snapshot['files'].items():
            if path in LIVING:
                continue
            if path == revised_note:
                expected = revision['current_sha256']
            require(digest(ROOT/path) == expected, 'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path] == expected,
                    'Conflicting old source binding: '+path)
            old_sources[path] = expected
        for entry in snapshot['reports']:
            path, expected = entry['path'], entry['sha256']
            require(digest(ROOT/path) == expected, 'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path] == expected,
                    'Conflicting old report binding: '+path)
            old_reports[path] = expected
    cover = prior['frozen_five_degree_cover']
    require(digest(ROOT/cover['path']) == cover['sha256'], 'Five-degree cover changed')
    driver = prior['frozen_v7_cover_driver']
    require(digest(ROOT/driver['path']) == driver['sha256'], 'Frozen cover driver changed')

    files = set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()}
    reports, loaded = [], {}
    for name in REPORTS:
        path = BASE/name
        report = read(path)
        require(report['status'] == 'PASS', 'Nonpassing report: '+name)
        count = report.get('check_count', report.get('checks'))
        inventory = report.get('check_names', report.get('checks'))
        require(type(count) is int and count > 0 and isinstance(inventory, list)
                and len(inventory) == count, 'Invalid check inventory: '+name)
        sources = report.get('source_sha256', report.get('sources'))
        require(isinstance(sources, dict) and bool(sources), 'Missing source bindings: '+name)
        for source, expected in sources.items():
            require(digest(ROOT/source) == expected, 'Stale source: '+name+' / '+source)
            files.add(source)
        zero = {key: value for key, value in report.items()
                if (key.startswith('optical_') or key in ('observations_instantiated',
                    'actual_optical_data_or_expressions_evaluated')) and type(value) is int}
        require(bool(zero) and all(value == 0 for value in zero.values()),
                'Missing or nonzero optical execution counters: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                            check_count=count, verified_source_bindings=sorted(sources),
                            verified_zero_execution_fields=sorted(zero)))
        loaded[name] = report

    hardware = loaded['hardware_transport.json']
    require(hardware['glass_caps'] == [12, 12, 10] and hardware['beam_radian_cap'] == 52
            and hardware['beam_degree_cap'] == '286/315' and hardware['distance_cap'] == '145/64'
            and hardware['gap_cap'] == '12265/4032', 'Hardware constants changed')
    rotor = loaded['seven_degree_rotor_transport.json']
    require(rotor['response_caps'] == [49, 44, 56] and rotor['time_mean'] == '199/40'
            and rotor['time_variance'] == '13333/1600'
            and rotor['centered_speed_sup_coefficient'] == 1791
            and rotor['centered_speed_rms_squared_coefficient'] == 1079973,
            'Centered rotor constants changed')
    require(rotor['outer_identifiability_proved'] is False
            and rotor['anchor_exact_fit_existence_proved'] is False, 'Rotor scope changed')
    audit = loaded['seven_degree_outer_profile_independent_audit.json']
    require(audit['independent_vertex_support_cases'] == 729,
            'Independent support audit changed')
    bindings = {path: digest(ROOT/path) for path in sorted(files)}
    snapshot = dict(
        date='2026-09-27', status='PASS', phase='seven_degree_full13_outer_transport_and_conditional_full18_localization',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),
                                                    sha256=PREVIOUS_SHA, preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=dict(cover, unchanged=True),
        frozen_v7_cover_driver=dict(driver, unchanged=True),
        reports=reports, report_checks=sum(x['check_count'] for x in reports), files=bindings,
        living_log_updates={p: dict(previous_sha256=prior['files'][p], current_sha256=bindings[p])
                            for p in sorted(LIVING)},
        retained_five_degree_contraction=prior['retained_five_degree_contraction'],
        retained_seven_degree_conditional_inner_inverse=prior['new_seven_degree_conditional_inner_inverse'],
        retained_nominal_seven_degree_triangular_algorithm=prior['nominal_seven_degree_triangular_algorithm'],
        full13_outer_forward_transport=dict(proved=True, wedge_angle_degrees=[-7, 7],
            all_native_other_priors_retained=True, arbitrary_candidate_rotors=True,
            optical_numerical_execution=False, inverse_outer_sensitivity_proved=False),
        conditional_full18_localization=dict(proved=True, anchor_only_requires_sign_coverage=True,
            anchor_may_be_outside_outer_cell=True, anchor_may_have_nonzero_residual=True,
            coordinates_retained=18, coupled_halfspaces=32, generic_exact_kernel_implemented=True,
            optical_source_bound_residual_minorant_required=True, actual_observed_exclusion_executed=False,
            global_profile_feedback_requires_whole_original_domain_minorant=True,
            integrated_into_frozen_cover_driver=False),
        primary_research=dict(retained=True, sparse_sampling_transfer_requires_tail_and_alias_bounds=True,
            generic_analytic_obstruction_is_not_an_optical_ambiguity=True),
        optical_numerical_evaluations=0, observations_instantiated=0,
        full18_recovery_proved=False, useful_global_runtime_proved=False,
        T1_through_T10_statuses_unchanged=True, goal_completed=False,
    )
    with output.open('x', encoding='utf-8') as handle:
        json.dump(snapshot, handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(status='PASS', reports=len(reports), checks=snapshot['report_checks'],
                          files=len(bindings), preserved_snapshots=len(snapshots),
                          preserved_reports=len(old_reports), preserved_sources=len(old_sources),
                          snapshot=output.relative_to(ROOT).as_posix(), sha256=digest(output))))


if __name__ == '__main__':
    main()
