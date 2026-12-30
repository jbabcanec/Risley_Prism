"""Check the unbounded-turn interval lemmas with the project's pinned Lean."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'direct_inverse_2026_12_22'))
import verify_compression as replay
if __name__=='__main__':
    path=HERE.parent/'count_frontier_2026_12_23'/'lean'
    sys.path.insert(0,str(path))
    import verify_bridge
    class Sources:
        def __truediv__(self,name):
            if (HERE/name).is_file(): return HERE/name
            return verify_bridge.Sources()/name
    replay.HERE=Sources()
    replay.TARGETS={'Turn.lean':{'band_selection','band_join','turn_floor_zone'},
                    'Sort.lean':{'hit_on_one_turn'},
                    'MinimumCount.lean':{'count_threshold_iff'},
                    'SingularBounds.lean':{'svd_support_exclusion'},
                    'OvalSupport.lean':{'oval_supported'},
                    'OvalBounds.lean':{'oval_gains_supported'},
                    'WitnessBridge.lean':{'tick_program','gains_minimum_two'},
                    'Kernel.lean':{'tick_mass','tick_mean_mono','quartic_tick_bounds'}}
    cache=Path.home()/'AppData/Local/Temp/WedgeGerms-841aa197d6'
    if len(sys.argv)==1 and (cache/'.lake/build/lib/lean/Mathlib.olean').exists():
        sys.argv.extend(['--mathlib-root',str(cache)])
    replay.main()
