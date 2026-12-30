"""Isolated tamper controls for the strict native quarter label adapter."""
from pathlib import Path
from copy import deepcopy
import json,sys,tempfile,hashlib
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'cover'))
import verify_temporal_quarter_tree_v2 as verifier

def main():
    original=verifier.IBEX;valid=dict(cells=[dict(id=3,fine_key=1971505980,phase=5)])
    controls=[]
    with tempfile.TemporaryDirectory(prefix='quarter_label_',dir=HERE) as temp:
        verifier.IBEX=Path(temp);(verifier.IBEX/'temporal_lp3').mkdir()
        path=verifier.IBEX/'temporal_lp3/selection.json'
        def check(value):
            path.write_text(json.dumps(value));return verifier.selected_choice()
        check(valid)
        for name,change in (
            ('different_valid_cell_assigned_id3',lambda x:x['cells'][0].update(fine_key=1971505981)),
            ('different_quarter',lambda x:x['cells'][0].update(phase=4)),
            ('wrong_identity',lambda x:x['cells'][0].update(id=4)),
            ('duplicate_identity',lambda x:x['cells'].append(deepcopy(x['cells'][0]))),
            ('missing_choice',lambda x:x.update(cells=[]))):
            changed=deepcopy(valid);change(changed)
            try:check(changed)
            except ValueError:controls.append(name)
            else:raise AssertionError('Accepted corrupted selection: '+name)
    verifier.IBEX=original
    chosen,digest=verifier.selected_choice()
    out=dict(status='PASS',actual_selected_fine_key=chosen['fine_key'],actual_selected_quarter=chosen['phase'],
        selection_sha256=digest,negative_label_controls=controls,proof_artifacts_mutated=False,
        scope='Only metadata-label adapter tested here; numerical arithmetic uses mandatory live verifier',
        source_sha256=hashlib.sha256(Path(verifier.__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
    path=HERE/'normalized_temporal/tree_quarter3/label_controls.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':main()
