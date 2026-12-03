"""Bind seven-degree branch research without widening the inverse guarantee."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
PREVIOUS = BASE/'profiled_cover_acceptance_manifest_v7.json'
PREVIOUS_SHA = 'ee80ff0bf2f4367213e0aedf62e70d7c177485466b2ca3206bb668f02c21454d'
REPORTS = ('seven_degree_research_control.json',
           'seven_degree_branch_independent_audit.json',
           'seven_degree_smoothness_control.json')
RESEARCH = (
    ('Ryu and Boyd, Primer on Monotone Operator Methods (2016)',
     'https://web.stanford.edu/~boyd/papers/pdf/monotone_primer.pdf',
     'tmp/pdfs/seven_degree_2026_09_27/monotone_primer'),
    ('Nemirovski, Prox-Method with Rate of Convergence O(1/t) (2004)',
     'https://www2.isye.gatech.edu/~nemirovs/SIOPT_042562-1.pdf',
     'tmp/pdfs/seven_degree_2026_09_27/nemirovski_2004'),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    output = BASE/'seven_degree_research_manifest_v8.json'
    if output.exists():
        raise FileExistsError('Snapshot exists; use a new version')
    assert digest(PREVIOUS) == PREVIOUS_SHA
    prior = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    snapshots = []
    for entry in prior['prior_snapshots']:
        path = ROOT/entry['path']
        assert digest(path) == entry['sha256'], entry['path']
        snapshots.append(json.loads(path.read_text(encoding='utf-8')))
    snapshots.append(prior)
    old_sources, old_reports = set(), set()
    revised_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = prior['carried_forward_prior_note_revision']
    for snapshot in snapshots:
        for name, sha in snapshot['files'].items():
            if name in LIVING:
                continue
            if name == revised_note:
                sha = revision['current_sha256']
            assert digest(ROOT/name) == sha, name
            old_sources.add(name)
        for report in snapshot['reports']:
            assert digest(ROOT/report['path']) == report['sha256'], report['path']
            old_reports.add(report['path'])
    cover = prior['frozen_five_degree_cover']
    assert digest(ROOT/cover['path']) == cover['sha256']
    files = set(LIVING) | {relative(Path(__file__)),
        'tmp/pdfs/seven_degree_2026_09_27/root_source_index.json',
        'tmp/pdfs/seven_degree_2026_09_27/monotone_primer_page14.png'}
    reports, loaded = [], {}
    for name in REPORTS:
        path = BASE/name
        report = json.loads(path.read_text(encoding='utf-8'))
        assert report['status'] == 'PASS', name
        assert type(report['check_count']) is int and report['check_count'] > 0
        for source, sha in report['source_sha256'].items():
            assert digest(ROOT/source) == sha, (name, source)
            files.add(source)
        for field in ('optical_values', 'optical_records', 'optical_states',
                      'optical_records_instantiated', 'optical_states_evaluated',
                      'optical_expression_evaluations', 'optical_numerical_evaluations', 'optical_forward_calls',
                      'optical_contractor_visits', 'sampled_rotor_states'):
            if field in report:
                assert report[field] == 0, (name, field)
        reports.append(dict(path=relative(path), sha256=digest(path),
                            check_count=report['check_count']))
        loaded[name] = report
    branch = loaded['seven_degree_branch_independent_audit.json']
    assert branch['native_wedge_degrees'] == 7 and branch['native_beam_axis_degrees'] == 25
    assert branch['root_squared_lower'] == '759/16384'
    assert branch['conservative_root_lower'] == '1/5'
    assert branch['conservative_vertical_lower'] == '1/20'
    assert branch['applies_to_all_real_times'] is True
    assert branch['inverse_guarantee_proved'] is False
    assert branch['positive_propagation_leg_lengths_proved'] is False
    smoothness = loaded['seven_degree_smoothness_control.json']
    assert smoothness['rational_bounds']['Mu'] == '27319693/131072'
    assert smoothness['rational_bounds']['Mv'] == '11056767/8192'
    assert smoothness['whole14_coefficient_bounds_computed'] is False
    assert smoothness['inverse_criterion_verified'] is False
    primary_sources = []
    for title, url, stem in RESEARCH:
        paths = [stem+'.pdf', stem+'.txt']
        assert all((ROOT/p).is_file() for p in paths), title
        files.update(paths)
        primary_sources.append(dict(title=title, url=url,
            retained_files={p:digest(ROOT/p) for p in paths},
            use='primary text read by the research agent; theorem hypotheses and limitations stated in the research note'))
    result = dict(date='2026-09-27', status='PASS',
        phase='seven_degree_branch_safety_and_smooth_inverse_research',
        prior_snapshots=prior['prior_snapshots']+[
            dict(path=relative(PREVIOUS), sha256=PREVIOUS_SHA, preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        reports=reports, files={p: digest(ROOT/p) for p in sorted(files)},
        primary_research=primary_sources,
        living_log_updates={p: dict(previous_sha256=prior['files'][p], current_sha256=digest(ROOT/p))
                            for p in sorted(LIVING)},
        frozen_five_degree_cover=dict(cover, unchanged=True),
        established=[
            'The native three-wedge ±7-degree cube has strictly transmitted axiswise refraction and forward outgoing directions for all native beam/glass values and arbitrary rotors at every time.',
            'Uniform normalized exit-radicand lower759/16384, exit-root lower1/5 and outgoing-vertical lower1/20 follow from exact rational scalar inequalities.',
            'The same branch bounds hold on a rational transformed outer box containing the native seven-degree cube and full native beam prior.',
            'Positive margins support explicit single-prism first-order Taylor remainder bounds; source-bound multistage propagation remains a separate task.',
        ],
        conditional_inverse_range_unchanged='|sin(ax_i)|<=7/80, containing ±5 degrees, with outer hardware and rotors supplied',
        general_seven_degree_inverse='OPEN', broad_full18_inverse='OPEN',
        transmitted_fifteen_degree_inverse='OPEN', goal_completed=False,
        optical_states_numerically_evaluated=0, optical_records_instantiated=0,
        optical_forward_calls=0, optical_contractor_visits=0,
        limits=[
            'Transmission and positive direction do not prove inverse uniqueness, conditioning, reconstruction or initialization robustness.',
            'No positive signed propagation-leg length, aperture or floating-model discrepancy bound is established.',
            'A rational outer coordinate box is not a claim of native membership for all its points.',
            'A stronger global inverse criterion is a research target until its optical quantitative inequalities are proved.',
            'Single-prism derivative constants do not by themselves bound the complete14D coefficient or inverse map.',
            'No numerical optical experiment or new full18 solver outcome was executed.',
        ])
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', reports=len(reports), files=len(files),
        old_reports_preserved=len(old_reports), old_files_preserved=len(old_sources),
        output=str(output))))


if __name__ == '__main__':
    main()
