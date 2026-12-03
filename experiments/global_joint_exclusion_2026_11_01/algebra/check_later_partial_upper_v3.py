"""Replay independent physical-point derivative controls under correlated Q."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import later_partial_upper_v3 as kernel
import later_partial_upper_512_v3_certificate as gate
from native_direction_caps import ROOT,HERE,plain


if __name__=='__main__':
    started=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    basis=gate.basis(record,1,96);radius=basis['output_strip_abs_upper']
    parent_path=HERE/'later_partial_upper_v2_controls.json';parent=json.loads(parent_path.read_text())
    checked=[]
    for point in parent['rows']:
        for previous in point['rows']:
            cell=tuple(tuple(map(F,p)) for p in previous['box']);face=previous['face_index']
            fresh=kernel.enclosure(cell,face,radius,bits=96)
            assert fresh['kind']=='bounded' and fresh['partial_upper']>=F(previous['independent_derivative_interval'][1])
            checked.append(dict(face_index=face,box=cell,independent_derivative_interval=previous['independent_derivative_interval'],
                bound=fresh['partial_upper'],contracted_geometry=fresh['contracted_geometry']))
    checkpoint=gate.derive(record,face_index=1,max_nodes=7,seconds=1)
    assert checkpoint['pending_cells'] and not gate.verify(record,checkpoint)
    result=dict(status='PASS_LATER_PARTIAL_V3_CONTROLS',independent_interval_AD_box_checks=len(checked),
        upstream_correlation_controls_sha256=hashlib.sha256((HERE/'upstream_position_correlation_controls.json').read_bytes()).hexdigest(),
        independent_point_source_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),rows=checked,
        incomplete_checkpoint_rejected=True,foundation_binding=basis['foundation_binding'],
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(kernel.__file__),Path(gate.__file__))},
        seconds=time.perf_counter()-started,complete_512_upper_proof_claimed_here=False,global_recovery_proved=False)
    out=HERE/'later_partial_upper_v3_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n');print(json.dumps({k:plain(v) for k,v in result.items() if k!='rows'}),flush=True)
