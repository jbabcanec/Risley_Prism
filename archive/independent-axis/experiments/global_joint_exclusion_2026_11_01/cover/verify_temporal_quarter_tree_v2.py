"""Strict selection-label binding around the preserved live tree verifier."""
from pathlib import Path
import json
import verify_temporal_quarter_tree as previous
IBEX=previous.IBEX;ROOT=previous.ROOT;lp=previous.lp;sha=previous.sha

def selected_choice():
    path=IBEX/'temporal_lp3/selection.json';selected=lp.decode(json.loads(path.read_text()))
    matches=[row for row in selected['cells'] if row['id']==3]
    if len(matches)!=1 or matches[0]['fine_key']!=1971505980 or matches[0]['phase']!=5:
        raise ValueError('Cell3 is not the declared wrong-permutation quarter label')
    return matches[0],sha(path)

def derive():
    chosen,selection_sha=selected_choice()
    result=previous.derive()  # always executes the entire pinned numerical chain
    after,after_sha=selected_choice()
    if after_sha!=selection_sha or lp.dual.digest(after)!=lp.dual.digest(chosen):raise ValueError('Selection changed during replay')
    if lp.dual.digest(chosen['full_original_native_cell'])!=lp.dual.digest(result['original_full_native_cell']):raise ValueError('Original native rectangle does not match selected label')
    run=json.loads((IBEX/'normalized_temporal/tree_quarter3/cover55.json').read_text())
    covered=run['result']['accuracy_covered']
    result.update(schema='risley.replayed_temporal_quarter_cell_cover.v2',fine_key=chosen['fine_key'],quarter_phase=chosen['phase'],
        selected_quarter_label_bound=True,selection_sha256=selection_sha,accuracy_covered_leaves=covered,
        status='CERTIFIED_PARTIAL_NATIVE_CELL_EXCLUSION' if result['frontier_count'] else 'CERTIFIED_NATIVE_CELL_EXCLUSION' if not covered else 'CERTIFIED_NATIVE_CELL_ACCURACY_COVER')
    result['source_hashes'][str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    return result

def verify(certificate):
    try:return lp.dual.digest(derive())==lp.dual.digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,RuntimeError,previous.subprocess.SubprocessError):return False

if __name__=='__main__':
    path=IBEX/'normalized_temporal/tree_quarter3/certificate_v2.json'
    if path.exists():raise FileExistsError(path)
    result=derive();lp.save(path,result)
    print(json.dumps({k:result[k] for k in ('status','fine_key','quarter_phase','frontier_count','accuracy_covered_leaves','complete_original_cell_exclusion','global_recovery_proved')}),flush=True)
