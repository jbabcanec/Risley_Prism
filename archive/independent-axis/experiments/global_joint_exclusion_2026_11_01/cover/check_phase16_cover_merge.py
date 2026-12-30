"""Closed-boundary, incompatible-bound, and resolution controls for cover merge."""
from pathlib import Path
import json
import merge_phase16_complete_covers as gate
import numpy as np


def main():
    out=gate.HERE/'phase16_cover_merge_controls.json'
    if out.exists():raise FileExistsError(out)
    first=np.zeros(3,dtype=gate.current.signed.STATE_DTYPE);first['key']=1;first['phase']=[0,1,2]
    for j in range(3):first['b'+str(j)]=100
    first['a0'][1]=10
    tail=first.copy();tail['a0'][0]=60;tail['b0'][0]=90;tail['a0'][1]=0;tail['b0'][1]=9
    coarse=first[:1].copy();coarse['a0'][0]=30;coarse['b0'][0]=80
    merged,report=gate.reconcile(first,tail,coarse)
    if len(merged)!=1 or int(merged['phase'][0])!=0 or (int(merged['a0'][0]),int(merged['b0'][0]))!=(60,80):raise AssertionError('Shared interval or phase-parent mapping failed')
    if report['coarse_removed_after_fine_intersection']!=1 or report['incompatible_amplitude_intersections']!=1:raise AssertionError('Repeated exclusion counted twice')
    reversed_result,_=gate.reconcile(tail,first,coarse)
    if reversed_result.tobytes()!=merged.tobytes():raise AssertionError('Cover intersection depends on input order')
    # A point intersection at a common closed endpoint must survive.
    coarse['a0'][0]=0;tail['b0'][1]=10
    equality,_=gate.reconcile(first,tail,coarse)
    if len(equality)!=2 or (int(equality['a0'][1]),int(equality['b0'][1]))!=(10,10):raise AssertionError('Closed endpoint incorrectly excluded')
    try:gate.reconcile(np.r_[first,first[-1:]],tail,coarse)
    except ValueError:pass
    else:raise AssertionError('Duplicate fine label accepted')
    report=dict(status='PASS',closed_endpoint_retained=True,strict_interval_conflict_excluded=True,
        coarse_parent_resolution_checked=True,overlapping_exclusions_not_double_counted=True,
        intersection_commutes=True,duplicate_labels_rejected=True,
        merge_source_sha256=gate.current.completed.sha(Path(gate.__file__)),
        source_sha256=gate.current.completed.sha(Path(__file__)),global_recovery_proved=False)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
