"""Freeze v13 evidence after read-only preservation and source-hash replay.

No optical packages or numerical evaluators are imported. The only write
is exclusive creation of the new immutable snapshot.
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS = BASE/'seven_degree_outer_transport_manifest_v12.json'
PREVIOUS_SHA = 'e66f85c3a1fc1f24da213980e1669f0cedce0c04887e4ae4c500ed2eb8d94e34'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
REPORTS = (
    'seven_degree_generator_gap.json',
    'seven_degree_generator_gap_independent_audit.json',
    'seven_degree_complex_strip.json',
    'seven_degree_complex_strip_independent_audit.json',
    'optical_harmonic_selection.json',
    'optical_harmonic_selection_independent_audit.json',
    'seven_degree_residual_minorant_v13_control.json',
    'partial_inner_minorant_independent_audit.json',
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(path):
    return path.replace('\\', '/')


def main():
    output = BASE/'seven_degree_spectral_minorant_manifest_v13.json'
    if output.exists():
        raise FileExistsError('Frozen snapshot already exists; use a new version')
    require(digest(PREVIOUS) == PREVIOUS_SHA, 'Frozen v12 snapshot changed')
    prior = read(PREVIOUS)
    snapshots = []
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path']) == entry['sha256'],
                'Prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots) == 12, 'Expected twelve earlier snapshots')
    revision = prior['carried_forward_prior_note_revision']
    revised_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    require(revision == snapshots[1]['explicitly_recorded_earlier_note_revision'][revised_note],
            'Historical note revision exception changed')
    old_sources, old_reports, source_spellings = {}, {}, set()
    for snapshot in snapshots:
        for spelling, expected in snapshot['files'].items():
            path = canonical(spelling)
            if path in LIVING:
                continue
            if path == revised_note:
                expected = revision['current_sha256']
            require(digest(ROOT/path) == expected, 'Frozen source changed: '+spelling)
            require(path not in old_sources or old_sources[path] == expected,
                    'Conflicting old source binding: '+spelling)
            old_sources[path] = expected
            source_spellings.add(spelling)
        for entry in snapshot['reports']:
            path, expected = canonical(entry['path']), entry['sha256']
            require(digest(ROOT/path) == expected, 'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path] == expected,
                    'Conflicting old report binding: '+path)
            old_reports[path] = expected
    cover, driver = prior['frozen_five_degree_cover'], prior['frozen_v7_cover_driver']
    for entry in (cover, driver):
        require(digest(ROOT/entry['path']) == entry['sha256'], 'Frozen cover or driver changed')

    files = set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()}
    reports, loaded = [], {}
    for name in REPORTS:
        path, report = BASE/name, read(BASE/name)
        require(report['status'] == 'PASS', 'Nonpassing report: '+name)
        count = report.get('check_count', report.get('checks'))
        inventory = report.get('check_names', report.get('checks'))
        require(type(count) is int and count > 0 and isinstance(inventory,list)
                and len(inventory) == count, 'Invalid check inventory: '+name)
        sources = report.get('source_sha256', report.get('sources'))
        require(isinstance(sources,dict) and bool(sources), 'Missing source bindings: '+name)
        for source, expected in sources.items():
            require(digest(ROOT/source) == expected, 'Stale source: '+name+' / '+source)
            files.add(canonical(source))
        zero = {key:value for key,value in report.items()
                if (key.startswith('optical_') or key.startswith('actual_optical_')
                    or key == 'observations_instantiated') and type(value) is int}
        require(bool(zero) and all(value == 0 for value in zero.values()),
                'Missing or nonzero optical execution counters: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),
            check_count=count,verified_source_bindings=sorted(sources),
            verified_zero_execution_fields=sorted(zero)))
        loaded[name] = report

    gap = loaded['seven_degree_generator_gap.json']
    require(gap['uniform_relative_gap'] == '3/22400'
            and gap['optical_catalog_certified'] is False, 'Generator theorem scope changed')
    strip = loaded['seven_degree_complex_strip.json']
    require(strip['rho_radians'] == '1/128' and strip['axis_norm_cap'] == 1000
            and strip['complex_signal_norm_cap'] == 2000
            and strip['physical_wedge_degrees'] == [-7,7]
            and strip['useful_order_three_accuracy_proved'] is False
            and strip['actual_tail_lower_bound_claimed'] is False, 'Complex-strip scope changed')
    harmonic = loaded['optical_harmonic_selection.json']
    require(harmonic['circular_mode_counts'] == [3,3,22,22,73,73]
            and harmonic['odd_mode_counts'] == [6,6,44,44,146,146]
            and harmonic['useful_optical_tail_certified'] is False, 'Harmonic support scope changed')
    residual = loaded['seven_degree_residual_minorant_v13_control.json']
    require(residual['full200'] == dict(coefficient_nodes=88560,residual_nodes=93386,
            physical_inputs=18,formal_targets=400,actual_output_rows=400), 'Source shape changed')
    require(loaded['partial_inner_minorant_independent_audit.json']['independent_exact_function_comparisons']
            == 786, 'Independent generic minorant comparisons changed')
    bindings = {path:digest(ROOT/path) for path in sorted(files)}
    snapshot = dict(date='2026-09-27',status='PASS',
        phase='seven_degree_spectral_structure_and_source_bound_conditional_residual_minorants',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),
                                                    sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(source_spellings),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=dict(cover,unchanged=True),
        frozen_v7_cover_driver=dict(driver,unchanged=True),
        reports=reports,report_checks=sum(entry['check_count'] for entry in reports),files=bindings,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p])
                            for p in sorted(LIVING)},
        retained_five_degree_contraction=prior['retained_five_degree_contraction'],
        retained_seven_degree_conditional_inner_inverse=prior['retained_seven_degree_conditional_inner_inverse'],
        retained_nominal_seven_degree_triangular_algorithm=prior['retained_nominal_seven_degree_triangular_algorithm'],
        retained_full13_outer_forward_transport=prior['full13_outer_forward_transport'],
        retained_conditional_full18_localization=prior['conditional_full18_localization'],
        primary_research=prior['primary_research'],
        generator_gap=dict(proved=True,physical_wedge_degrees=[-7,7],
            uniform_relative_gap='3/22400',finite_catalog_kernel_conditional=True,
            all_label_sampled_separation_required=True,actual_optical_catalog_certified=False),
        complex_strip=dict(proved=True,rho_radians='1/128',axis_norm_cap=1000,
            complex_signal_norm_cap=2000,all_native_real_hardware_source_retained=True,
            useful_low_order_tail_proved=False,actual_tail_lower_bound_claimed=False),
        harmonic_structure=dict(proved=True,circular_support_modulo_four=1,
            finite_lag_odd_projection_necessary_rank_test=True,
            aliases_and_collisions_retained=True,actual_optical_gate_executed=False),
        actual_source_minorant=dict(compiler_implemented=True,full200_symbolically_compiled=True,
            physical_coordinates_retained=18,formal_targets_uninstantiated=400,
            generic_whole_product_taylor_kernel_audited=True,
            original_domain_and_feedback_context_binding_implemented=True,
            optical_numerical_minorant_executed=False,anchor_sign_transport_premises_verified=False,
            useful_optical_exclusion_proved=False,integrated_into_frozen_cover_driver=False),
        optical_numerical_evaluations=0,observations_instantiated=0,
        full18_recovery_proved=False,useful_global_runtime_proved=False,
        T1_through_T10_statuses_unchanged=True,goal_completed=False)
    require(snapshot['report_checks'] == 480, 'Unexpected current check inventory')
    with output.open('x',encoding='utf-8') as handle:
        json.dump(snapshot,handle,indent=2)
        handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],
        files=len(bindings),preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(source_spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__ == '__main__':
    main()
