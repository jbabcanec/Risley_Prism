"""Replay the count sweep proofs with Lean 4.33.0 and a compatible Mathlib."""

from pathlib import Path
import sys


def main():
    here = Path(__file__).resolve().parent
    base = here.parents[1]
    sys.path.insert(0, str(base / 'direct_inverse_2026_12_22'))
    import verify_compression as replay

    replay.HERE = here
    replay.TARGETS = {'MinimumCount.lean': {
        'lower_of_rejection',
        'countSweep_result',
        'count_no_iff',
        'count_minimum_iff',
        'countResult_code_le',
        'countSweep_sandwich',
        'countResolve_result',
        'countResolve_uncertainty',
        'countSearch_result',
        'countSearch_uncertainty',
        'countSearch_bound',
        'countSearch_terminates',
        'count_threshold_iff',
        'count_certificate_iff',
        'contactReply_valid',
        'contact_closed',
        'contact_open',
        'count_no_oracle_only_algorithm',
        'countSearch_contact',
    }}
    if '--mathlib-root' not in sys.argv and not any(s.startswith('--mathlib-root=') for s in sys.argv):
        built = Path.home() / 'AppData/Local/Temp/WedgeGerms-841aa197d6'
        if any((p/'Mathlib.olean').is_file() for p in replay.libraries(built)):
            sys.argv.extend(['--mathlib-root', str(built)])
    replay.main()


if __name__ == '__main__':
    main()
