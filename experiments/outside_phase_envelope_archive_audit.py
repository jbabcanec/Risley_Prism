"""Read-only applicability of frozen analytic envelopes to saved specifications.

No scan evaluation, truth regeneration, parameter fitting or optical decision.
Coverage concerns ideal mathematical observations, not an unbudgeted simulator
or measurement discrepancy. The envelope source is frozen before this audit.
"""
from fractions import Fraction as Q
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
MODULE = ROOT/'experiments/outside_phase_envelopes.py'
PROOF = ROOT/'paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md'
FROZEN = ROOT/'experiments/results/outside_2026_09_17/phase_envelopes_scalar_controls.json'
OUTPUT = ROOT/'experiments/results/outside_2026_09_17/phase_envelope_archive_audit.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rational(value):
    return [value.numerator, value.denominator]


def main():
    if OUTPUT.exists():
        raise FileExistsError('Preserve the previous applicability audit')
    frozen = json.loads(FROZEN.read_text(encoding='utf-8'))
    assert frozen['passed']
    for name, expected in frozen['source_hashes'].items():
        assert digest(ROOT/name) == expected, f'Unfrozen source: {name}'
    before = {p.relative_to(ROOT).as_posix(): digest(p)
              for p in [MODULE, PROOF, Path(__file__)]}
    spec = importlib.util.spec_from_file_location('frozen_phase_envelopes', MODULE)
    envelope = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(envelope)
    eta, step = Q(1, 100000), Q(3, 1000)
    radian_factor = (envelope.pi_bracket()[1]/180)**2 * step
    start = time.monotonic()
    total = admissible = enclosed = 0
    refusals = {}
    selected = []
    seen = set()
    input_hash = hashlib.sha256()
    failure = None
    try:
        with INPUT.open('rb') as stream:
            for line_number, line in enumerate(stream, 1):
                input_hash.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row['seed0'], row['case'])
                if key in seen:
                    raise AssertionError(f'Duplicate specification {key}')
                seen.add(key)
                total += 1
                if row['physical']['status'] != 'certified_admissible':
                    continue
                admissible += 1
                p = [Q(x) for x in row['truth']]
                assert len(p) == 18
                caps = [abs(x) for x in p[3:6]]
                beam_cap = max(abs(p[14]), abs(p[15]))
                result = envelope.from_degrees(caps, beam_cap, bits=64)
                if result['status'] != 'certified_envelope':
                    reason = result['reason']
                    refusals[reason] = refusals.get(reason, 0)+1
                    continue
                enclosed += 1
                constants = result['normal_output_constants']
                bounds = [m*radian_factor*a for m, a in zip(constants, caps)]
                qualifying = [j for j, bound in enumerate(bounds) if bound <= eta]
                if qualifying:
                    selected.append(dict(seed0=key[0], case=key[1], source_line=line_number,
                        qualifying_prisms_zero_based=qualifying,
                        wedge_caps_degrees=[rational(a) for a in caps],
                        beam_cap_degrees=rational(beam_cap),
                        response_constants=[rational(m) for m in constants],
                        phase_output_bounds=[rational(b) for b in bounds],
                        earlier_saved_eta_1e_5_obstruction=
                            row['accuracy_by_noise']['1e-05']['native_impossible']))
                if admissible % 3000 == 0:
                    print(json.dumps(dict(processed_admissible=admissible,
                        certified_envelopes=enclosed, ideal_specifications_covered=len(selected))), flush=True)
        assert (total, admissible) == (18402, 15759)
        assert input_hash.hexdigest() == digest(INPUT)
        assert before == {p.relative_to(ROOT).as_posix(): digest(p)
                          for p in [MODULE, PROOF, Path(__file__)]}
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
    report = dict(passed=failure is None, failure=failure,
        total_saved_failures=total, saved_admissible_specifications=admissible,
        certified_all_time_envelopes=enclosed, uncertified_envelopes=admissible-enclosed,
        refusal_reasons=refusals, ideal_specifications_covered=len(selected),
        previous_saved_obstruction_overlap=sum(r['earlier_saved_eta_1e_5_obstruction'] for r in selected),
        selected=selected, eta=rational(eta), phase_change_degrees=rational(step),
        native_phase_error_floor=rational(step/2),
        new_archive_observation_classifications=0, noiseless_recoveries=0,
        optical_scan_evaluations=0, optical_inverse_decisions=0, regenerated_truths=0,
        saved_records_read=total, elapsed_seconds=time.monotonic()-start,
        scalar_envelope_computations=admissible,
        source_hashes=dict(before, **{INPUT.relative_to(ROOT).as_posix(): input_hash.hexdigest()}),
        frozen_control_report_sha256=digest(FROZEN),
        scope='Ideal outputs of saved specifications under the stated reduced mathematical model. '
              'No new bound to original archived or floating regenerated observations. '
              'An uncertified envelope is not physical exclusion or evidence of identifiability.')
    with OUTPUT.open('x', encoding='utf-8') as output:
        output.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('selected', 'source_hashes')}), flush=True)
    if failure:
        raise AssertionError(failure)


if __name__ == '__main__':
    main()
