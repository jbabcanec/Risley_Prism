"""Replay grown conditional regions and count their exact retained-grid union."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from copy import deepcopy
import hashlib,json,struct,time
import numpy as np
import directed_rotor_magnitude as magnitude
import grow_magnitude_regions as grow

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def decode(value):
    if isinstance(value,dict):
        if set(value)=={'numerator','denominator'}:return F(value['numerator'],value['denominator'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


def replay(report,record,schedule,*,traces=True):
    if report['source_sha256']!=sha(grow.__file__) or report['kernel_source_hashes']!=magnitude.sources():raise ValueError('Changed growth/proof sources')
    kernel=magnitude.Kernel(record);caps=tuple(report['partial_caps']);all_cells=set();accepted=0
    if caps!=(4096,1024,1024):raise ValueError('Changed cap scheduling scope')
    if report['actual_exclusions_proved'] is not False or report['global_recovery_proved'] is not False:raise ValueError('Conditional proof promoted')
    if len(report['regions'])!=32 or len(set(report['selected_schedule_ids']))!=32:raise ValueError('Changed region schedule')
    for region,seed_id in zip(report['regions'],report['selected_schedule_ids']):
        original=schedule['cells'][seed_id];seed=[[n,n+1] for n in original['speed_bins']]
        if region['original_schedule_id']!=seed_id or region['original_grid_box']!=seed or region['wedge_signs']!=original['wedge_signs']:raise ValueError('Original native cell changed')
        box=region['grown_grid_box']
        if len(box)!=3 or any(type(v) is not int for p in box for v in p):raise ValueError('Noninteger grid box')
        if any(not 0<=a<=c<d<=b<=700 for (a,b),(c,d) in zip(box,seed)):raise ValueError('Growth omitted its seed or left prior')
        if tuple(tuple(p) for p in region['speed_intervals'])!=grow.native(box):raise ValueError('Changed native grid map')
        if not kernel.verify_conditional(grow.native(box),region['wedge_signs'],caps,region['conditional_kernel_report'],pairs=region['pairs']):raise ValueError('Final region arithmetic failed')
        if region['conditional_kernel_report']['status']!='CONDITIONAL_CONTRADICTION':raise ValueError('Unclosed final region')
        if traces:
            for attempt in region['attempt_trace']:
                fresh=kernel.evaluate(grow.native(attempt['grid_box']),region['wedge_signs'],caps,pairs=region['pairs'])
                actual=fresh['status']=='CONDITIONAL_CONTRADICTION'
                if actual!=attempt['accepted']:raise ValueError('Changed growth attempt')
                if actual:
                    accepted+=1
                    if fresh['witness']['strict_gap']!=attempt['strict_gap']:raise ValueError('Changed exact growth gap')
        span=1
        for a,b in box:span*=b-a
        if span!=region['grid_cell_span']:raise ValueError('Changed grid span')
        signs=tuple(region['wedge_signs'])
        all_cells.update((indices,signs) for indices in product(*(range(a,b) for a,b in box)))
    if len(all_cells)!=report['exact_total_grid_union_span'] or grow.union_count(report['regions'])!=len(all_cells):raise ValueError('Changed union count')
    return all_cells,accepted


if __name__=='__main__':
    started=time.perf_counter();report_path=HERE/'directed_magnitude_grown_regions_conditional.json'
    schedule_path=HERE/'secant_magnitude_selected_cells.json';record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    report=decode(json.loads(report_path.read_text()));record=json.loads(record_path.read_text());schedule=json.loads(schedule_path.read_text())
    if report['record_sha256']!=sha(record_path) or report['schedule_sha256']!=sha(schedule_path):raise ValueError('Changed record/schedule')
    cells,accepted=replay(report,record,schedule)
    cube_path=ROOT/schedule['cube_path']
    if sha(cube_path)!=schedule['cube_sha256']:raise ValueError('Changed retained-cube source')
    with cube_path.open('rb') as stream:M,done=struct.unpack('<II',stream.read(8))
    if M!=1400 or done!=22750:raise ValueError('Incomplete original cube')
    n=M//2;W=(M+63)//64;cube=np.memmap(cube_path,dtype='<u8',mode='r',offset=8,shape=(M,M,W))
    retained=[]
    for bins,signs in sorted(cells):
        i,j,k=(v+(n if s>0 else 0) for v,s in zip(bins,signs))
        if not ((int(cube[i,j,k//64])>>(k%64))&1):retained.append((bins,signs))
    rejected=[]
    for key in ('scope','native_map','gap','union'):
        bad=deepcopy(report)
        if key=='scope':bad['actual_exclusions_proved']=True
        elif key=='native_map':bad['regions'][0]['speed_intervals'][0][0]-=F(1,100)
        elif key=='gap':bad['regions'][0]['conditional_kernel_report']['witness']['strict_gap']+=1
        else:bad['exact_total_grid_union_span']+=1
        try:replay(bad,record,schedule,traces=False)
        except ValueError:rejected.append(key)
        else:raise AssertionError('Tamper passed: '+key)
    result=dict(status='PASS_CONDITIONAL_REGION_REPLAY',regions=32,exact_attempts_replayed=report['exact_attempt_count'],
        exact_positive_attempts=accepted,exact_union_grid_cells=len(cells),
        already_excluded_by_order_cube=len(cells)-len(retained),distinct_retained_cube_cells_covered=len(retained),
        retained_union_binding=hashlib.sha256(json.dumps(retained,separators=(',',':')).encode()).hexdigest(),
        record_sha256=sha(record_path),growth_artifact_sha256=sha(report_path),cube_sha256=sha(cube_path),
        source_sha256=sha(__file__),tampering_rejected=rejected,seconds=time.perf_counter()-started,
        optical_caps_still_require_authoritative_composition=True,actual_exclusions_proved=False,global_recovery_proved=False)
    out=HERE/'directed_magnitude_grown_regions_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
