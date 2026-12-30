"""Exact conditional growth of a deterministic retained-cell witness schedule.

Each accepted expansion uses the unchanged fixed observation pair and fresh
exact trig checking. The optical composition gate is deliberately not bypassed:
this file proposes larger cells; it does not promote any actual exclusion.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,json,time
import directed_rotor_magnitude as magnitude

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encode(value):
    if isinstance(value,F):return dict(numerator=value.numerator,denominator=value.denominator)
    raise TypeError(type(value))


def choose(cells,positive_ids,count):
    unique={}
    for index in positive_ids:
        row=cells[index];key=(tuple(row['speed_bins']),tuple(row['wedge_signs']))
        unique.setdefault(key,index)
    pool=list(unique.values());chosen=[max(pool,key=lambda i:cells[i]['numerical_gap'])]
    def distance(i,j):
        a,b=cells[i],cells[j]
        return sum((x-y)**2 for x,y in zip(a['speed_bins'],b['speed_bins']))+700**2*sum(x!=y for x,y in zip(a['wedge_signs'],b['wedge_signs']))
    while len(chosen)<min(count,len(pool)):
        remaining=[i for i in pool if i not in chosen]
        chosen.append(max(remaining,key=lambda i:(min(distance(i,j) for j in chosen),-i)))
    return chosen


def native(box):return tuple((F(a-350,100),F(b-350,100)) for a,b in box)


def union_count(regions):
    """Exact integer grid volume by disjoint coordinate slabs, per orthant."""
    total=0
    for orthant in sorted({tuple(r['wedge_signs']) for r in regions}):
        boxes=[r['grown_grid_box'] for r in regions if tuple(r['wedge_signs'])==orthant]
        xcuts=sorted({v for box in boxes for v in box[0]})
        for x0,x1 in zip(xcuts,xcuts[1:]):
            active=[b for b in boxes if b[0][0]<=x0 and x1<=b[0][1]]
            ycuts=sorted({v for box in active for v in box[1]})
            for y0,y1 in zip(ycuts,ycuts[1:]):
                intervals=sorted(b[2] for b in active if b[1][0]<=y0 and y1<=b[1][1])
                merged=[]
                for lo,hi in intervals:
                    if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
                    else:merged.append([lo,hi])
                total+=(x1-x0)*(y1-y0)*sum(hi-lo for lo,hi in merged)
    return total


def main():
    started=time.perf_counter();schedule_path=HERE/'secant_magnitude_selected_cells.json'
    conditional_path=HERE/'directed_rotor_magnitude_selected_conditional.json'
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    schedule=json.loads(schedule_path.read_text());prior_result=json.loads(conditional_path.read_text())
    if prior_result['schedule_sha256']!=sha(schedule_path):raise ValueError('Changed witness schedule')
    record=json.loads(record_path.read_text());kernel=magnitude.Kernel(record,bits=96)
    selected=choose(schedule['cells'],prior_result['conditional_positive_ids'],32)
    caps=(F(4096),F(1024),F(1024));regions=[];attempts=0
    for original_id in selected:
        row=schedule['cells'][original_id];wedges=tuple(row['wedge_signs']);w=row['proposed_witness']
        pairs=[(w['axis'],w['k'],w['l'])];box=[[v,v+1] for v in row['speed_bins']]
        original=[p[:] for p in box];trace=[]
        def evaluate(proposal):
            nonlocal attempts
            attempts+=1
            result=kernel.evaluate(native(proposal),wedges,caps,pairs=pairs)
            okay=result['status']=='CONDITIONAL_CONTRADICTION'
            trace.append(dict(grid_box=[p[:] for p in proposal],accepted=okay,
                strict_gap=result['witness']['strict_gap'] if okay else None))
            return okay,result
        okay,proof=evaluate(box)
        if not okay:raise ValueError('Scheduled witness failed exact initial replay')
        for axis in (2,0,1):
            for side in (0,1):
                step=1;direction=-1 if side==0 else 1;edge=0 if side==0 else 700
                while box[axis][side]!=edge:
                    proposal=[p[:] for p in box]
                    proposal[axis][side]=max(0,box[axis][side]-step) if side==0 else min(700,box[axis][side]+step)
                    okay,result=evaluate(proposal)
                    if okay:box=proposal;proof=result;step*=2;continue
                    good=box[axis][side];bad=proposal[axis][side]
                    while abs(good-bad)>1:
                        middle=(good+bad)//2;proposal=[p[:] for p in box];proposal[axis][side]=middle
                        okay,result=evaluate(proposal)
                        if okay:good=middle;box=proposal;proof=result
                        else:bad=middle
                    break
        final=kernel.evaluate(native(box),wedges,caps,pairs=pairs)
        if final['status']!='CONDITIONAL_CONTRADICTION':raise ValueError('Final grown box failed')
        regions.append(dict(id=len(regions),original_schedule_id=original_id,wedge_signs=wedges,
            pairs=pairs,original_grid_box=original,grown_grid_box=box,
            speed_intervals=native(box),grid_cell_span=prod(b-a for a,b in box),
            attempt_trace=trace,conditional_kernel_report=final,actual_exclusion_proved=False))
        print(json.dumps(dict(regions=len(regions),last_span=regions[-1]['grid_cell_span'],attempts=attempts,seconds=time.perf_counter()-started)),flush=True)
    report=dict(schema='conditional_directed_magnitude_region_growth.v1',regions=regions,
        selected_schedule_ids=selected,partial_caps=caps,axis_growth_order=(2,0,1),
        exact_grid_step=F(1,100),full_native_phases_and_remaining_hardware=True,
        exact_individual_grid_spans=[r['grid_cell_span'] for r in regions],
        exact_total_grid_union_span=union_count(regions),
        retained_cube_intersection_not_yet_counted=True,
        source_sha256=sha(__file__),kernel_source_hashes=magnitude.sources(),
        record_sha256=sha(record_path),schedule_sha256=sha(schedule_path),
        conditional_schedule_sha256=sha(conditional_path),
        exact_attempt_count=attempts,seconds=time.perf_counter()-started,
        actual_exclusions_proved=False,global_recovery_proved=False)
    out=HERE/'directed_magnitude_grown_regions_conditional.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2,default=encode)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('regions','partial_caps','exact_grid_step')}),flush=True)


if __name__=='__main__':main()
