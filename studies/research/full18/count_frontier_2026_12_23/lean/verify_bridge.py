"""Rebuild all five modules from source using the pinned checker."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RANK = HERE.parent / 'rank'


class Sources:
    def __truediv__(self, name):
        return (RANK if name in {'SingularBounds.lean', 'OvalSupport.lean', 'OvalBounds.lean'} else HERE) / name


def main():
    sys.path.insert(0, str(HERE.parents[1] / 'direct_inverse_2026_12_22'))
    import verify_compression as replay

    replay.HERE = Sources()
    replay.TARGETS = {
        'MinimumCount.lean': {'count_threshold_iff', 'count_certificate_iff', 'countSearch_terminates'},
        'SingularBounds.lean': {'svd_support_exclusion'},
        'OvalSupport.lean': {'oval_supported'},
        'OvalBounds.lean': {'rounded_oval_signs', 'oval_gains_supported'},
        'WitnessBridge.lean': {
            'cell_scan_covers',
            'spectral_no_support',
            'spectral_minimum_two',
            'drive_delta',
            'drive_speed_envelope',
            'drive_instantaneous_speed',
            'drive_winding',
            'drive_cell_offset',
            'smooth_tick_bounds',
            'smooth_tick_period',
            'tickLine_knots',
            'tickLine_period',
            'tickLine_nonexpanding',
            'oval_minimum_two',
            'tick_program',
            'gains_minimum_two',
        },
    }
    if '--mathlib-root' not in sys.argv and not any(s.startswith('--mathlib-root=') for s in sys.argv):
        built = Path.home() / 'AppData/Local/Temp/WedgeGerms-841aa197d6'
        if any((p/'Mathlib.olean').is_file() for p in replay.libraries(built)):
            sys.argv.extend(['--mathlib-root', str(built)])
    replay.main()


if __name__ == '__main__':
    main()
