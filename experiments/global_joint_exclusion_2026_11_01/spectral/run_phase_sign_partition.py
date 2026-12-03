"""Cover all native phase ranges by eight closed half-range boxes.

Each child keeps all ordered speeds, all32 wedge/beam sign orthants, and
all remaining native coordinates. Exact equal-volume aggregation counts
the implicit complements as retained. No symmetry or truth input is used.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sampled_sign_cones as sc
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode


def phase_boxes():
    return tuple(product(((F(-18),F(0)),(F(0),F(18))),repeat=3))


def summary(engine,step,children):
    step=fc.q(step);n=F(7)/step
    if step<=0 or n.denominator!=1:raise ValueError('Valid exact speed step required')
    expected=phase_boxes()
    if len(children)!=len(expected):raise ValueError('All eight phase boxes required')
    for proof,phase in zip(children,expected):
        if (fc.digest(proof['phase_intervals'])!=fc.digest(phase) or
                proof['speed_step']!=step or proof['certificate_binding']!=engine.binding or
                proof['total_grid_sign_cells']!=32*int(n)**3):
            raise ValueError('Changed child domain, record binding or cell count')
    excluded=sum(p['excluded_grid_sign_cells'] for p in children)
    total=8*32*int(n)**3
    return dict(schema='sampled_sign_phase_partition.v1',certificate_binding=engine.binding,
        source_hashes=sc.sources(),aggregator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_prior=engine.prior,speed_step=step,phase_partition=expected,
        phase_box_weight=F(1,8),sign_orthants_per_phase_box=32,
        children=children,excluded_grid_phase_sign_cells=excluded,
        total_grid_phase_sign_cells=total,retained_grid_phase_sign_cells=total-excluded,
        excluded_fraction_of_full_original_native_prior=F(excluded,total),
        coverage='All eight Cartesian products of closed [-18,0] and [0,18] degree intervals; overlap only at zero boundaries',
        implicit_complement='All child speed/phase/sign grid cells not excluded by exact sign predicates are retained',
        all18_unknown=True,all_ordered_speed_triples=True,all_other_native_ranges_full=True,
        candidate_or_generator_read=False,global_recovery_proved=False)


def verify_partition(engine,proof):
    try:
        expected=summary(engine,proof['speed_step'],proof['children'])
        if fc.digest(expected)!=fc.digest(proof):return False
        return all(engine.verify_grid(child,expected_phase_intervals=phase)
                   for child,phase in zip(proof['children'],phase_boxes()))
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def main():
    start=time.perf_counter();record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record);step=F(1,40)
    children=[];timings=[]
    for index,phase in enumerate(phase_boxes()):
        t=time.perf_counter();child=engine.grid(step,phase);elapsed=time.perf_counter()-t
        children.append(child);timings.append(elapsed)
        print(json.dumps(dict(phase_box=index,phase_intervals=[[str(a),str(b)] for a,b in phase],
            excluded_fraction=float(child['excluded_fraction_of_declared_speed_phase_sign_domain']),
            construction_seconds=elapsed)),flush=True)
    proof=summary(engine,step,children)
    # Structural mutations are rejected before expensive child regeneration.
    tamper=[]
    for kind in ('count','phase_order','missing_phase','record_binding','source'):
        damaged=deepcopy(proof)
        if kind=='count':damaged['excluded_grid_phase_sign_cells']+=1
        elif kind=='phase_order':damaged['children'][0],damaged['children'][1]=damaged['children'][1],damaged['children'][0]
        elif kind=='missing_phase':damaged['children']=damaged['children'][:-1]
        elif kind=='record_binding':damaged['certificate_binding']='0'*64
        else:damaged['source_hashes']['fake']='0'*64
        assert not verify_partition(engine,damaged);tamper.append(kind)
    t=time.perf_counter();assert verify_partition(engine,proof);replay=time.perf_counter()-t
    wrapper=dict(proof=proof,execution=dict(status='pass',construction_seconds_by_phase=timings,
        full_replay_seconds=replay,runtime_seconds=time.perf_counter()-start,python=sys.version,
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        tampering_rejected=tamper,source_hashes_at_execution=sc.sources()))
    output=HERE/'speed_sign_phase_halves_0p025.json'
    output.write_text(json.dumps(wrapper,indent=2,default=encode)+'\n',encoding='utf-8')
    assert fc.digest(decode(json.loads(output.read_text()))['proof'])==fc.digest(proof)
    print(json.dumps(dict(status='pass',output=str(output),
        excluded_fraction=float(proof['excluded_fraction_of_full_original_native_prior']),
        excluded=proof['excluded_grid_phase_sign_cells'],total=proof['total_grid_phase_sign_cells'],
        replay_seconds=replay,runtime_seconds=wrapper['execution']['runtime_seconds'],
        global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
