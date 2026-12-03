"""Fail-closed proof gate for the complete actual-X second-face cover.

The underlying ``second_face_x_monotonicity.verify`` checks checkpoint
integrity and deliberately permits partial covers. This module is the
positive theorem gate: a partial checkpoint can never verify here.
Every successful certify/verify call replays every terminal leaf.
"""
from pathlib import Path
import hashlib,json
import second_face_x_weighted_cover as checkpoint
from native_direction_caps import ROOT,digest,plain


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def _path(relative):
    path=(ROOT/relative).resolve()
    path.relative_to(ROOT.resolve())
    if not path.is_file():raise ValueError('Missing second-face checkpoint')
    return path


def _header(record,path,report):
    if not report['complete'] or report['pending'] or report['pending_count']!=0:
        raise ValueError('A partial derivative cover is not a monotonicity proof')
    if report['status']!='COMPLETE_DERIVATIVE_COVER':raise ValueError('Incomplete derivative cover')
    sources=dict(report['source_hashes'])
    sources[str(Path(__file__).relative_to(ROOT))]=_sha(Path(__file__))
    return dict(format='verified_actual_X_second_face_monotonicity_v1',
        model='independent_axis',record_binding=digest(record),
        checkpoint_file=str(path.relative_to(ROOT)),checkpoint_sha256=_sha(path),
        checkpoint_proof_binding=report['proof_binding'],source_hashes=sources,
        visited_nodes=report['visited_nodes'],positive_leaves=report['positive_leaves'],
        nonphysical_leaves=report['nonphysical_leaves'],pending_count=0,
        smallest_positive_lower=report['smallest_positive_lower'],
        scope='comparable compatible actual X endpoint order boxes on the original native prior',
        root_floors=report['root_floors'],outgoing_abs_caps=report['outgoing_abs_caps'],
        complete=True,every_terminal_leaf_arithmetic_replayed=True,
        second_face_positive_on_actual_X_order_boxes=True,
        unrestricted_native_monotonicity_proved=False,
        first_face_partial_proved=False,temporal_order_disjunction_proved=False,
        global_recovery_proved=False,candidate_read=False,truth_read=False)


def certify(record,checkpoint_file):
    path=_path(checkpoint_file);report=json.loads(path.read_text())
    result=_header(record,path,report)
    if not checkpoint.verify(record,report):raise ValueError('Full derivative arithmetic replay failed')
    result['certificate_binding']=digest(result)
    return result


def verify(record,certificate):
    try:
        path=_path(certificate['checkpoint_file']);report=json.loads(path.read_text())
        expected=_header(record,path,report);expected['certificate_binding']=digest(expected)
        if digest(certificate)!=digest(expected):return False
        return checkpoint.verify(record,report)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,json.JSONDecodeError):return False


if __name__=='__main__':
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    start=__import__('time').perf_counter();cert=certify(record,a.checkpoint)
    a.output.write_text(json.dumps(plain(cert),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='VERIFIED',nodes=cert['visited_nodes'],seconds=time.perf_counter()-start,
        second_face_positive_on_actual_X_order_boxes=True,global_recovery_proved=False)),flush=True)
