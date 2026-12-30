"""Inspect existing full-record outer boxes; no new optical contraction."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.reduced_rotor_ports import reduced_graph_rotor_problem


def decode(v):
    if isinstance(v,dict):
        if set(v)=={'numerator','denominator'}:
            return F(int(v['numerator']),int(v['denominator']))
        return {k:decode(w) for k,w in v.items()}
    if isinstance(v,list):
        return [decode(w) for w in v]
    return v


if __name__=='__main__':
    source=ROOT/'experiments/global_recovery_2026_11_01/contractor/dyadic_native_prior_200.json'
    saved=decode(json.loads(source.read_text()))
    assert saved['result']['termination']=='fixed_point'
    graph=build_reduced_transfer_graph(200)
    out=[]
    for j in range(3):
        problem=reduced_graph_rotor_problem(graph,saved['result']['box'],prism_index=j)
        assert problem['status']=='ready',problem
        branches=[]
        nonzero_radius=F(1,50)
        full_small_circle_retained=all(lo <= -nonzero_radius <= nonzero_radius <= hi
            for rectangle in problem['rectangles'] for lo,hi in rectangle)
        for branch in problem['branches']:
            # At z=(0,0), every speed rotation preserves zero. All halfplanes
            # hold exactly iff their RHS is nonnegative, and zero is in disk.
            zero_feasible=branch['radius2']>=0 and all(row[3]>=0 for row in branch['rows'])
            branches.append(dict(sign=branch['sign'],rows=len(branch['rows']),
                zero_rotor_feasible_at_every_speed=zero_feasible,
                radius_1_over_50_circle_retained_at_every_speed=bool(
                    full_small_circle_retained and nonzero_radius**2<=branch['radius2']
                    and problem['phase_tangent_interval'][0]<=0<=problem['phase_tangent_interval'][1])))
        out.append(dict(prism=j,branches=branches))
    result=dict(input_state_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_record_sha256=saved['record_sha256'],prisms=out,
        no_speed_exclusion_possible_from_these_disk_halfplanes=all(
            b['zero_rotor_feasible_at_every_speed'] for p in out for b in p['branches']),
        collective_wedge_cut_also_insufficient_for_these_marginals=all(
            b['radius_1_over_50_circle_retained_at_every_speed'] for p in out for b in p['branches']),
        scope='Exact weakness of the existing marginal rotor-disk outer problem, not feasibility of the joint optical system',
        note='Radius 1/50 exceeds the data-derived collective wedge lower threshold 8333/500000. If its full circle remains in every rectangle, even that collective cut leaves every speed feasible in this marginal rotor problem. Joint optical correlations remain necessary.',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),ROOT/'risley_lattice/reduced_transfer_graph.py',
                      ROOT/'risley_lattice/reduced_rotor_ports.py')},
        new_optical_contractions=0,truth_read=False,global_recovery_proved=False)
    (HERE/'rotor_port_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
