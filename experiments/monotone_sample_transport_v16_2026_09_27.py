"""Free exact interpolation/flow controls; no optical values or evaluations."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import json
import sys
import sympy as s

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import monotone_sample_transport_v16_2026_09_27 as k


def vertices_feasible(costs,intervals):
    """Independent exact bounded-polytope vertex oracle, no path closure."""
    n=len(costs);rows=[]
    for i,(lo,hi) in enumerate(intervals):
        a=[F(0)]*n;a[i]=F(1);rows.append((tuple(a),hi))
        a=[F(0)]*n;a[i]=F(-1);rows.append((tuple(a),-lo))
    for i in range(n):
        for j in range(n):
            if i==j or costs[i][j] is None:continue
            a=[F(0)]*n;a[i]=1;a[j]=-1;rows.append((tuple(a),costs[i][j]))
    if any(costs[i][i] is not None and costs[i][i]<0 for i in range(n)):return False
    for group in combinations(rows,n):
        mat=s.Matrix([a for a,b in group])
        if mat.det()==0:continue
        x=tuple(F(v) for v in mat.inv()*s.Matrix([b for a,b in group]))
        if all(sum(a[j]*x[j] for j in range(n))<=b for a,b in rows):return True
    return False


def main():
    checks=[]
    def check(name,condition):
        assert bool(condition),name
        checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    points=((F(1,3),F(-2,5)),(F(3,4),F(1,7)),(F(-1,4),F(2,3)))
    lower=(F(1,5),F(2,7));upper=(F(3,2),F(7,4))
    costs=k.slope_box_costs(points,lower,upper)
    # Independent support by every box vertex, rather than the sign formula.
    supports=0
    for i,j in product(range(3),repeat=2):
        expected=max(sum(v[t]*(points[i][t]-points[j][t]) for t in range(2))
                     for v in product(*zip(lower,upper)))
        assert costs[i][j]==expected;supports+=1
    check('box support equals independent vertex maxima',True)
    check('signed cost need not be a metric',k.slope_box_costs(((0,),(1,)),(1,),(2,))[0][1]==-1)
    check('directed support triangle',all(costs[i][j]<=costs[i][z]+costs[z][j]
          for i,j,z in product(range(3),repeat=3)))
    vals=tuple(F(4,3)+F(2,3)*p[0]+F(3,5)*p[1] for p in points)
    intervals=tuple((v-F(1,10),v+F(1,8)) for v in vals)
    result=k.directed_interval_feasibility(costs,intervals)
    check('known affine slope-box function retained',result['feasible'] is True)
    check('fresh interval replay',k.verify_directed_interval_feasibility(costs,intervals,result))
    check('complete support closure adds no strength',result['closure']==costs)
    # Formula (6) tested by independent coordinate increments away from source points.
    uppers=tuple(p[1] for p in intervals);probes=0
    for x,y,t in product((F(-1,2),F(1,6),F(4,5)),(F(-2,3),F(2,9),F(5,4)),(F(1,20),F(2,3))):
        p=(x,y);v=k.cone_extension_value(p,points,uppers,lower,upper)
        for axis in range(2):
            q=list(p);q[axis]+=t
            delta=k.cone_extension_value(q,points,uppers,lower,upper)-v
            assert lower[axis]*t<=delta<=upper[axis]*t;probes+=1
    check('constructed extension obeys independent coordinate increments',True)
    check('extension matches all permitted sample intervals',all(lo<=k.cone_extension_value(
        p,points,uppers,lower,upper)<=hi for p,(lo,hi) in zip(points,intervals)))
    comparisons=0
    small=k.slope_box_costs(((F(-1,3),),(F(2,5),)),(F(1,4),),(F(5,3),))
    for a,b in product((F(-2),F(-1,4),F(3,2)),repeat=2):
        bands=((a,a+F(1,3)),(b,b+F(2,5)))
        cert=k.directed_interval_feasibility(small,bands)
        assert cert['feasible']==vertices_feasible(small,bands);comparisons+=1
    for shift in (F(-3),F(-1,2),F(0),F(1,3),F(4)):
        bands=(intervals[0],(intervals[1][0]+shift,intervals[1][1]+shift),intervals[2])
        cert=k.directed_interval_feasibility(costs,bands)
        assert cert['feasible']==vertices_feasible(costs,bands);comparisons+=1
    check('independent rational vertex feasibility comparisons',True)
    sparse=((0,1,None),(None,0,1),(None,None,0))
    bands=((3,3),(0,3),(0,0))
    check('raw edges alone do not reject sample intervals',all(
        sparse[i][j] is None or bands[i][0]<=bands[j][1]+sparse[i][j]
        for i,j in product(range(3),repeat=2)))
    cert=k.directed_interval_feasibility(sparse,bands)
    check('shortest path detects strict combined interval contradiction',
          cert['feasible'] is False and cert['closure'][0][2]==2)
    boundary=k.directed_interval_feasibility(sparse,((2,2),(0,3),(0,0)))
    check('shortest path boundary retained',boundary['feasible'] is True and boundary['values']==(2,1,0))
    cycle=k.directed_interval_feasibility(((0,-1),(0,0)),((-10,10),(-10,10)))
    check('negative directed cycle detected',cycle['reason']=='negative_cycle' and cycle['feasible'] is False)
    singleton=k.directed_interval_feasibility(((None,),),((F(5,7),F(5,7)),))
    check('singleton exact interval survives',singleton['values']==(F(5,7),))
    duplicate=k.slope_box_costs(((1,2),(1,2)),(1,1),(2,2))
    check('collision incompatible values rejected',k.directed_interval_feasibility(duplicate,((1,1),(2,2)))['feasible'] is False)
    check('collision shared endpoint survives',k.directed_interval_feasibility(duplicate,((1,2),(2,3)))['values']==(2,2))
    check('zero relaxation budget is unresolved',k.directed_interval_feasibility(costs,intervals,max_relaxations=0)['feasible'] is None)
    # A 200-row unrelated synchronized mixed-sign cloud. Not a rotor trajectory.
    cloud=((3,-1,0),)*100+((6,-2,0),)*100
    table=k.slope_box_costs(cloud,(1,1,1),(2,2,2))
    data=(7,)*100+(6,)*100;eta=F(1,2);flows=tuple((i,i+100,F(1,100)) for i in range(100))
    pair_limit2=2*200*eta*eta
    check('every separately RMS-inflated generic pair survives',all(
        (g:=F(data[i]-data[j])-table[i][j])<=0 or g*g<=pair_limit2
        for i,j in product(range(200),repeat=2)))
    cert=k.flow_noise_certificate(table,flows,data,eta,200);a=cert['aggregate_certificate']
    check('shared RMS flow strictly excludes mixed-sign cloud',cert['excluded'] is True)
    check('independent divergence and exact gap',a['divergence']==(F(1,100),)*100+(F(-1,100),)*100
          and a['gap']==2 and a['noise_squared']==1 and a['divergence_squared_norm']==F(1,50))
    relaxed=(6,)*100+(7,)*100
    check('independent affine relaxed function attains RMS lower bound',
          all(relaxed[i]==5+cloud[i][0]+2*cloud[i][1]+cloud[i][2] for i in range(200))
          and sum((data[i]-relaxed[i])**2 for i in range(200))==200)
    check('exact shared RMS boundary survives',not k.flow_noise_certificate(table,flows,data,1,200)['excluded'])
    check('fresh full flow replay',k.verify_flow_noise_certificate(table,flows,data,eta,200,cert))
    agg=k.aggregate_flow_noise_certificate(flows,-1,data,eta,200)
    check('aggregate and edge-derived exact gates agree',agg==a)
    check('aggregate provenance remains explicit',agg['total_bound_provenance'] is False
          and agg['source_binding_verified'] is False and agg['optical_realizability_proved'] is False)
    check('fresh aggregate replay',k.verify_aggregate_flow_noise_certificate(flows,-1,data,eta,200,agg))
    scaled=tuple((i,j,3*w) for i,j,w in flows)
    scaledcert=k.aggregate_flow_noise_certificate(scaled,-3,data,eta,200)
    check('flow scaling keeps strict decision and scales gap/norm',scaledcert['excluded'] and scaledcert['gap']==6
          and scaledcert['noise_squared']==9)
    repeated=tuple((i,j,w/2) for i,j,w in flows for _ in range(2))
    check('repeated flow edges add exactly',k.aggregate_flow_noise_certificate(repeated,-1,data,eta,200)['gap']==2)
    check('original RMS count retained for subsets',k.aggregate_flow_noise_certificate(((0,1,1),),0,(1,0),F(1,10),200)['excluded'] is False
          and k.aggregate_flow_noise_certificate(((0,1,1),),0,(1,0),F(1,10),2)['excluded'] is True)
    check('zero divergence has zero shared noise charge',k.aggregate_flow_noise_certificate(((0,1,1),(1,0,1)),0,(7,6),1,200)['noise_squared']==0)
    check('negative aggregate gap cannot exclude through squaring',not k.aggregate_flow_noise_certificate(((0,1,1),),100,(7,6),0,200)['excluded'])
    check('edge budget cannot exclude',not k.flow_noise_certificate(table,flows,data,eta,200,max_edges=0)['excluded'])
    for field,value in [('gap',3),('noise_squared',0),('divergence',(0,)*200),('excluded',False),('total_bound_provenance',True),('certificate_sha256','foreign')]:
        bad=deepcopy(agg);bad[field]=value
        check('corrupt aggregate '+field+' rejected',not k.verify_aggregate_flow_noise_certificate(flows,-1,data,eta,200,bad))
    bad=deepcopy(agg);bad['gap']=F(2);bad['excluded']=1
    check('Boolean versus integer certificate alias rejected',not k.verify_aggregate_flow_noise_certificate(flows,-1,data,eta,200,bad))
    check('changed caller data rejected',not k.verify_aggregate_flow_noise_certificate(flows,-1,(8,)+data[1:],eta,200,agg))
    check('changed caller aggregate bound rejected',not k.verify_aggregate_flow_noise_certificate(flows,0,data,eta,200,agg))
    check('changed caller original sample count rejected',not k.verify_aggregate_flow_noise_certificate(flows,-1,data,eta,201,agg))
    check('float input refused',refuses(lambda:k.aggregate_flow_noise_certificate((),0,(1.0,),0,1)))
    check('Boolean cost refused',refuses(lambda:k.directed_interval_feasibility(((True,),),((0,1),))))
    check('Boolean flow index refused',refuses(lambda:k.aggregate_flow_noise_certificate(((True,0,1),),0,(1,2),0,2)))
    check('Boolean sample count refused',refuses(lambda:k.aggregate_flow_noise_certificate((),0,(1,),0,True)))
    check('negative flow refused',refuses(lambda:k.aggregate_flow_noise_certificate(((0,1,-1),),0,(1,2),0,2)))
    check('negative RMS allowance refused',refuses(lambda:k.aggregate_flow_noise_certificate((),0,(1,),-1,1)))
    check('original sample count below selection refused',refuses(lambda:k.aggregate_flow_noise_certificate((),0,(1,2),0,1)))
    check('positive flow over missing edge refused',refuses(lambda:k.flow_noise_certificate(((0,None),(None,0)),((0,1,1),),(1,2),0,2)))
    check('malformed slope dimensions refused',refuses(lambda:k.slope_box_costs(((1,2),),(1,),(2,))))
    check('negative slope hypothesis refused',refuses(lambda:k.slope_box_costs(((1,),),(-1,),(2,))))
    paths=[Path(__file__).relative_to(ROOT).as_posix(),
        'risley_lattice/monotone_sample_transport_v16_2026_09_27.py',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md',
        'paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_support_vertices=supports,independent_coordinate_increment_checks=probes,
        independent_exact_polytope_comparisons=comparisons,generic_mixed_sign_rows=200,
        independently_inflated_pair_tests_survive=True,shared_RMS_flow_excludes=True,
        exact_generic_relaxed_RMS_distance='1',optical_source_binding_verified=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/monotone_sample_transport_v16.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),polytope_comparisons=comparisons,
                         report=out.relative_to(ROOT).as_posix())))


if __name__=='__main__':main()
