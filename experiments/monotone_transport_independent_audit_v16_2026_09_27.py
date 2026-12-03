"""Independent exact finite-potential and shared-noise checks, all nonoptical."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import monotone_sample_transport_v16_2026_09_27 as kernel


def main():
    checks=[]
    def check(name,value):assert value,name;checks.append(name)
    pairs=tuple((i,j) for i in range(3) for j in range(3) if i!=j)
    comparisons=0
    # Integral difference constraints have integral vertices. Here a more
    # direct independent exhaustive check suffices: every feasible integer
    # edge system with integer intervals admits the rounded-down potential.
    for entries in product((None,F(-1),F(1)),repeat=6):
        C=[[F(0) if i==j else None for j in range(3)] for i in range(3)]
        for (i,j),value in zip(pairs,entries):C[i][j]=value
        exact=kernel.directed_interval_feasibility(C,((0,2),)*3)
        brute=any(all(C[i][j] is None or p[i]-p[j]<=C[i][j] for i,j in pairs)
                  for p in product(range(3),repeat=3))
        assert exact['feasible']==brute
        if brute:
            p=exact['values'];assert all(0<=x<=2 for x in p)
            assert all(C[i][j] is None or p[i]-p[j]<=C[i][j] for i,j in pairs)
        comparisons+=1
    check('729 independently enumerated sparse directed systems',comparisons==729)
    points=((F(-2),F(1)),(F(0),F(0)),(F(1),F(3)))
    lo=(F(1,3),F(2,5));hi=(F(4,3),F(7,5))
    costs=kernel.slope_box_costs(points,lo,hi)
    vertices=tuple(product(*zip(lo,hi)))
    check('each directed support matches independent box-vertex maximization',all(
        costs[i][j]==max(sum(g*(x-y) for g,x,y in zip(v,points[i],points[j])) for v in vertices)
        for i in range(3) for j in range(3)))
    check('asymmetric support can be negative',any(v<0 for row in costs for v in row))
    check('exact support already satisfies every directed triangle',all(costs[i][j]<=costs[i][k]+costs[k][j] for i,j,k in product(range(3),repeat=3)))
    actual=tuple(sum(F(2,3)*x for x in point) for point in points)
    intervals=tuple((y-F(1,10),y+F(1,10)) for y in actual)
    proof=kernel.directed_interval_feasibility(costs,intervals)
    check('distinct cloud admits known interior-slope affine response',proof['feasible'])
    upper=tuple(hi for lo,hi in intervals)
    queries=tuple(product((F(-2),F(0),F(3)),repeat=2));delta=F(2,7)
    for x in queries:
        fx=kernel.cone_extension_value(x,points,upper,lo,hi)
        for j in range(2):
            nxt=tuple(v+(delta if i==j else 0) for i,v in enumerate(x))
            diff=kernel.cone_extension_value(nxt,points,upper,lo,hi)-fx
            assert lo[j]*delta<=diff<=hi[j]*delta
    check('18 asymmetric extension coordinate increments checked',len(queries)*2==18)
    # A distinct exact RMS boundary on four repeated generic features.
    flat=((F(0),),)*4;flatcost=kernel.slope_box_costs(flat,(1,),(3,))
    values=(F(3),F(1),-F(1),-F(3))
    flows=((0,3,F(1)),(0,2,F(2)),(1,3,F(2)))
    # divergence=(3,2,-2,-3), not parallel to y: verify noise geometry
    # independently, then use the exact KKT normal flow below.
    c=kernel.flow_noise_certificate(flatcost,flows,values,F(1,10),200)
    div=(F(3),F(2),-F(2),-F(3))
    check('multi-edge divergence independently recomputed',c['aggregate_certificate']['divergence']==div)
    check('original count200 retained for selected four rows',c['aggregate_certificate']['noise_squared']==F(52))
    check('independent functional/noise strict inequality',c['aggregate_certificate']['gap']==22 and c['excluded'])
    normal=((0,3,F(3)),(1,2,F(1)))
    boundary=kernel.flow_noise_certificate(flatcost,normal,values,F(1),20)
    check('KKT-normal equality survives exact RMS radius',not boundary['excluded'] and boundary['aggregate_certificate']['gap']==20 and boundary['aggregate_certificate']['noise_squared']==400)
    inside=kernel.flow_noise_certificate(flatcost,normal,values,F(9,10),20)
    check('KKT-normal strict smaller ball excludes',inside['excluded'])
    check('zero constant is primal nearest point at boundary',sum(y*y for y in values)==20)
    scaled=kernel.flow_noise_certificate(flatcost,tuple((i,j,7*w) for i,j,w in normal),values,F(9,10),20)
    check('positive flow scaling does not change verdict',scaled['excluded']==inside['excluded'])
    cycle=kernel.aggregate_flow_noise_certificate(((0,1,F(1)),(1,0,F(1))),0,(5,-8),0,200)
    check('zero divergence cycle cannot invent data contrast',cycle['divergence']==(0,0) and cycle['gap']==0 and not cycle['excluded'])
    incomplete=((0,F(1),None),(None,0,F(-3)),(None,None,0))
    bad=kernel.directed_interval_feasibility(incomplete,((0,0),(-10,10),(0,0)))
    check('two-edge path closes a missing negative pair',not bad['feasible'] and bad['closure'][0][2]==-2)
    capped=kernel.directed_interval_feasibility(costs,intervals,max_relaxations=0)
    check('work cap produces neither fit nor exclusion',capped['status']=='unresolved' and capped['feasible'] is None)
    check('fresh caller-bound replay succeeds',kernel.verify_flow_noise_certificate(flatcost,normal,values,F(9,10),20,inside))
    for field,value in (('excluded',False),('source_binding_verified',True)):
        changed=deepcopy(inside);changed[field]=value
        check('corruption refused '+field,not kernel.verify_flow_noise_certificate(flatcost,normal,values,F(9,10),20,changed))
    check('different original sample count rejects old proof',not kernel.verify_flow_noise_certificate(flatcost,normal,values,F(9,10),200,inside))
    check('different actual edge weights reject old proof',not kernel.verify_flow_noise_certificate(flatcost,flows,values,F(9,10),20,inside))
    check('all source and realizability claims remain false',not inside['source_binding_verified'] and not inside['optical_realizability_proved'] and not inside['full18_recovery_proved'])
    paths=('risley_lattice/monotone_sample_transport_v16_2026_09_27.py',
        'paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md',
        'experiments/monotone_transport_independent_audit_v16_2026_09_27.py',
        'paper/MONOTONE_TRANSPORT_INDEPENDENT_AUDIT_V16_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_sparse_potential_comparisons=comparisons,extension_increment_comparisons=18,
        optical_numerical_evaluations=0,observations_instantiated=0,full18_recovery_proved=False,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/monotone_transport_independent_audit_v16.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),sparse_comparisons=comparisons)))


if __name__=='__main__':main()
