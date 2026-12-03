"""Read-only application of theorem hypotheses to saved specifications.

This counts eligible archived parameter specifications, not certified archived
observations. No source truth generation, optics, or inverse calculation.
"""
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
NOTE = ROOT / 'paper/OUTSIDE_OBSERVABILITY_2026_09_17.md'
OUTPUT = ROOT / 'experiments/results/outside_2026_09_17/weak_phase_archive_audit.json'


def main():
    if OUTPUT.exists():
        raise FileExistsError('Preserve the previous hypothesis audit')
    started = time.monotonic()
    source_digest = hashlib.sha256()
    total = admissible = regular_family = 0
    selected = []
    seen = set()
    with INPUT.open('rb') as stream:
        for line_number, line in enumerate(stream, 1):
            source_digest.update(line)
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
            # Saved JSON round-trips binary64. Recover those exact rationals;
            # do not substitute exact-decimal coordinates for stored floats.
            p = [Q(x) for x in row['truth']]
            assert len(p) == 18
            if not (all(abs(x) <= 2 for x in p[3:6])
                    and all(abs(x) <= 5 for x in p[14:16])):
                continue
            regular_family += 1
            weak = [i for i in range(3) if abs(p[3+i]) <= Q(1, 125)]
            if not weak:
                continue
            selected.append(dict(seed0=key[0], case=key[1], source_line=line_number,
                weak_prisms_zero_based=weak,
                small_angle_coordinates={str(i): [p[i].numerator, p[i].denominator]
                    for i in [3, 4, 5, 14, 15]},
                earlier_saved_eta_1e_5_obstruction=
                    row['accuracy_by_noise']['1e-05']['native_impossible']))
    assert (total, admissible) == (18402, 15759)
    report = dict(passed=True, total_saved_failures=total,
        saved_admissible_specifications=admissible,
        regular_subfamily_specifications=regular_family,
        weak_phase_theorem_specifications=len(selected), selected=selected,
        earlier_obstruction_overlap=sum(r['earlier_saved_eta_1e_5_obstruction'] for r in selected),
        new_archive_observation_classifications=0,
        scope='The theorem applies to ideal mathematical outputs of eligible saved specifications. '
              'No discrepancy bound to original archived or regenerated floating observations was established.',
        source_hashes={str(INPUT.relative_to(ROOT)).replace('\\', '/'): source_digest.hexdigest(),
            str(NOTE.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(NOTE.read_bytes()).hexdigest(),
            str(Path(__file__).relative_to(ROOT)).replace('\\', '/'):
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        elapsed_seconds=time.monotonic()-started,
        optical_forward_evaluations=0, optical_inverse_decisions=0,
        saved_records_read=total, regenerated_truths=0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('selected', 'source_hashes')}))


if __name__ == '__main__':
    main()
