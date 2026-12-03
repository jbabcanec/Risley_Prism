"""Exact generic controls; no optical source, target, rotor or DAG is evaluated."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from itertools import combinations, product
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as a
from risley_lattice import terminal_tube_v17_2026_09_27 as k
from risley_lattice import terminal_output_band_v16_2026_09_27 as prior


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refused(name,call):
        try:call()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    options=dict(original_sample_count=200,axis_rms=(F(11,100),0),
        axis_multipliers=(1,0),radius2=1,speed_interval=(F(-1,1000),F(1,1000)))
    b=a.ExpressionBuilder();q=b.input('q');zero=b.constant(0)
    dag=b.freeze({'c0':q,'c1':q-1,'c2':q,'zero':zero})
    box={'q':(F(0),F(1))}
    rows=tuple((j,0,'c'+str(j),'zero',2) for j in range(3));dual=(-1,2,-1)
    cert=k.certify_terminal_tube(dag,box,rows,dual,**options)
    check('whole shared cell strictly excluded',cert['excluded'] and cert['status']=='excluded')
    check('one original N200 per-axis budget',cert['weighted_rms_energy_budget']==F(121,50))
    check('collected shared functional is five halves',cert['joint_functional_lower']==F(5,2))
    check('uncollected independent occurrence enclosure fails',cert['evaluation']['output_intervals'][k.GROUPED][0]==F(-3,2))
    check('whole speed support gives useful positive gap',cert['weighted_residual_energy_lower']>F(2499,1000)>F(121,50))
    check('source and all original operation domains retained',cert['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('source outputs retain actual node associations',cert['program']['dag'].outputs[:len(dag.outputs)]==dag.outputs)
    check('actual context replay',k.verify_terminal_tube(dag,box,rows,dual,cert,**options))
    check('no optical or existence assertion',not any(cert[n] for n in ('optical_source_binding_verified',
        'projection_premise_verified','slope_premise_verified','original_candidate_coverage_verified',
        'optical_exclusion_proved','physical_existence_proved','full18_recovery_proved')))
    rects=tuple((cert['evaluation']['output_intervals']['c'+str(j)],(F(0),F(0))) for j in range(3))
    check('independent center rectangles all retain zero',all(lo<=0<=hi for rect in rects for lo,hi in rect))
    check('independent rectangle recurrence gate cannot exclude',prior.recurrence_rectangle_gate(rects)['status']=='unresolved')
    # Every pair has a shared q witness, not merely separate interval overlap.
    pair_probes=0
    for qvalue in (F(0),F(1,7),F(1,2),F(6,7),F(1)):
        centers=(qvalue,qvalue-1,qvalue)
        for pair in combinations(range(3),2):
            rotor=sum(centers[j] for j in pair)/2
            cost=sum((2*(rotor-centers[j]))**2 for j in pair)
            assert abs(rotor)<=1 and cost<=2<F(121,50)
            pair_probes+=1
    check('all pairs have exact constant-rotor witnesses',pair_probes==15)
    x=sp.symbols('x',real=True);cs=(1-x*x)/(1+x*x);sn=2*x/(1+x*x)
    vx=-1+2*cs-(cs*cs-sn*sn);vy=-2*sn+2*cs*sn
    check('independent full rational norm identity',sp.cancel(vx*vx+vy*vy-16*x**4/(1+x*x)**2)==0)
    check('analytic whole interval support suffices',F(5,2)-F(8,1000001)>F(121,50))
    check('certified support encloses exact endpoint',
        -cert['rotor_cut']['lower']>=F(4,1000001))

    # Fifteen varying nuisance coordinates; none is set to an upstream truth.
    b15=a.ExpressionBuilder();xi=[b15.input('xi'+str(j)) for j in range(15)]
    shared=sum((z.square() for z in xi),b15.constant(0))/15
    d15=b15.freeze({'c0':shared,'c1':shared-1,'c2':shared,'zero':b15.constant(0)})
    b15box={n:(F(0),F(1)) for n in d15.input_names}
    c15=k.certify_terminal_tube(d15,b15box,rows,dual,**options)
    check('fifteen non-singleton shared inputs retained',len(c15['inputs'])==15 and all(lo<hi for lo,hi in c15['inputs'].values()))
    check('fifteen-input nonlinear cancellation gives same exclusion',c15['excluded'] and c15['joint_functional_lower']==F(5,2))

    # The implicit graph has wide independently represented center variables.
    ib=a.ExpressionBuilder();iq=ib.input('q');centers=[ib.input('s'+str(j)) for j in range(3)]
    iout={'c'+str(j):v for j,v in enumerate(centers)};iout['zero']=ib.constant(0)
    for j,v in enumerate(centers):iout['e'+str(j)]=v-iq+(1 if j==1 else 0)
    idag=ib.freeze(iout);ibox=dict(q=(F(0),F(1)),s0=(F(0),F(1)),s1=(F(-1),F(0)),s2=(F(0),F(1)))
    graph=dict(graph_equalities=('e0','e1','e2'),graph_multipliers=(-2,4,-2))
    independent=k.certify_terminal_tube(idag,ibox,rows,dual,**options)
    implicit=k.certify_terminal_tube(idag,ibox,rows,dual,**options,**graph)
    check('independent center box without graph remains unresolved',not independent['excluded'])
    check('center-free implicit graph restores joint bound',implicit['excluded'] and implicit['joint_functional_lower']==F(5,2))
    check('actual equality premises are bound to certificate',implicit['graph_zero_premises']==graph['graph_equalities'])
    check('implicit graph proof replay',k.verify_terminal_tube(idag,ibox,rows,dual,implicit,**options,**graph))
    wronggraph=dict(graph,graph_equalities=('e1','e0','e2'))
    check('foreign equality mapping rejected',not k.verify_terminal_tube(idag,ibox,rows,dual,implicit,**options,**wronggraph))
    # A shared radical is an opaque exact atom, not an independently selected value.
    rb=a.ExpressionBuilder();rq=rb.input('q');rs=[rb.input('s'+str(j)) for j in range(3)]
    atom=(1+rq.square()).sqrt();ro={'c'+str(j):v for j,v in enumerate(rs)};ro['zero']=rb.constant(0)
    for j,v in enumerate(rs):ro['e'+str(j)]=v-atom+(1 if j==1 else 0)
    rd=rb.freeze(ro);rbox=dict(q=(0,1),s0=(1,2),s1=(0,1),s2=(1,2))
    radical=k.certify_terminal_tube(rd,rbox,rows,dual,**dict(options,radius2=4),**graph)
    check('shared nonpolynomial graph atom cancels exactly',radical['excluded'] and radical['joint_functional_lower']==F(5,2))

    # Scalar projection including unattained endpoint and empty open touch.
    projection=k.restricted_projection((0,1),(False,False),(0,1),-1)
    check('open endpoint has a limiting projection',projection['projected_output']==0 and projection['distance']==1 and not projection['projection_is_attained'])
    check('limiting center is not a physical existence claim',projection['limiting_inverse_center_allowed'] and not projection['physical_root_existence_proved'])
    check('open interval touching band at excluded endpoint is empty',k.restricted_projection((0,1),(False,False),(-1,0),0)['status']=='empty')
    closed=k.restricted_projection((0,1),(True,False),(-1,0),0)
    check('included singleton endpoint retained',closed['status']=='projected' and closed['projection_is_attained'])
    check('half-open singleton interval is empty',k.restricted_projection((0,0),(True,False),(-1,1),0)['status']=='empty')
    check('closed singleton interval retained',k.restricted_projection((0,0),(True,True),(-1,1),1)['distance']==1)
    check('interior projection is observation center',k.restricted_projection((0,1),(False,False),(F(1,4),F(3,4)),F(1,2))['projected_output']==F(1,2))
    guard=k.rms_working_band_guard(0,(-2,2),200,F(11,100))
    check('whole original RMS coordinate inflation covered',guard['covered'] and guard['coordinate_squared_allowance']==F(121,50))
    check('selected-row count cannot justify a too-narrow band',not k.rms_working_band_guard(0,(-1,1),200,F(11,100))['covered'])
    check('working-band exact noise boundary retained',k.rms_working_band_guard(0,(-1,1),4,F(1,2))['covered'])
    check('working-band helper does not prove optical slope domain',not guard['band_is_inside_strict_monotonicity_domain_verified'])
    # Independent scalar nonlinear monotone family, endpoints by limits.
    projection_probes=0
    for s,y in product((F(j,8) for j in range(-7,8)),(-4,0,4)):
        c=F(-1) if y<0 else F(1) if y>0 else F(0)
        r=c**3+2*c;distance=abs(F(y)-r);value=s**3+2*s
        assert abs(value-y)>=2*abs(s-c)+distance
        assert (value-y)**2>=distance**2+4*(s-c)**2
        projection_probes+=1
    check('nonlinear scalar tube with open endpoints independently tested',projection_probes==45)

    # Zero weights/amplitude, both axes and exact energy boundaries.
    zb=a.ExpressionBuilder();z=zb.input('z');zd=zb.freeze({'center':z,'distance':zb.constant(0)})
    zrow=((0,0,'center','distance',1),)
    zopt=dict(original_sample_count=1,axis_rms=(0,0),axis_multipliers=(1,0),radius2=0,speed_interval=(-1,1))
    zc=k.certify_terminal_tube(zd,{'z':(0,0)},zrow,(0,),**zopt)
    check('zero wedge feasible branch never excluded',not zc['excluded'] and zc['weighted_residual_energy_lower']==0)
    bc=k.certify_terminal_tube(zd,{'z':(1,1)},zrow,(-1,),**dict(zopt,axis_rms=(1,0)))
    check('strict energy equality retained',not bc['excluded'] and bc['strict_energy_gap']==0)
    sc=k.certify_terminal_tube(zd,{'z':(1,1)},zrow,(-1,),**dict(zopt,axis_rms=(F(9,10),0)))
    check('strict residual budget violation excluded',sc['excluded'])
    both=k.certify_terminal_tube(zd,{'z':(1,1)},((0,0,'center','distance',1),(0,1,'center','distance',1)),(-2,-3),
        original_sample_count=1,axis_rms=(1,1),axis_multipliers=(2,3),radius2=0,speed_interval=(0,0))
    check('independent original axis budgets with nonunit multipliers',both['weighted_residual_energy_lower']==5==both['weighted_rms_energy_budget'] and not both['excluded'])
    db=a.ExpressionBuilder();dd=db.freeze({'center':db.constant(0),'distance':db.constant(2)})
    dc=k.certify_terminal_tube(dd,{},zrow,(0,),**dict(zopt,axis_rms=(1,0)))
    check('unattainable center contributes squared projection distance',dc['excluded'] and dc['weighted_residual_energy_lower']==4)
    refused('nonzero dual on zero axis refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},((0,1,'center','distance',1),),(1,),**zopt))
    refused('zero slope refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},((0,0,'center','distance',0),),(0,),**zopt))
    refused('negative slope refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},((0,0,'center','distance',-1),),(0,),**zopt))
    refused('duplicate row would reuse noise so refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},zrow+zrow,(0,0),**zopt))
    refused('row beyond original record refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},((1,0,'center','distance',1),),(0,),**zopt))
    refused('binary float problem input refused',lambda:k.certify_terminal_tube(zd,{'z':(0.0,1)},zrow,(0,),**zopt))
    refused('Boolean radius refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},zrow,(0,),**dict(zopt,radius2=True)))
    refused('negative radius refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},zrow,(0,),**dict(zopt,radius2=-1)))
    refused('all zero axis weights refused',lambda:k.certify_terminal_tube(zd,{'z':(0,1)},zrow,(0,),**dict(zopt,axis_multipliers=(0,0))))

    negb=a.ExpressionBuilder();nd=negb.freeze({'center':negb.constant(1),'distance':negb.constant(-1)})
    neg=k.certify_terminal_tube(nd,{},zrow,(-1,),**zopt)
    check('negative projection distance never accepted',not neg['excluded'] and neg['reason']=='projection_distance_nonnegativity_unresolved')
    for op in ('sqrt','reciprocal'):
        db=a.ExpressionBuilder();bad=db.constant(-1).sqrt() if op=='sqrt' else db.constant(0).reciprocal()
        dd=db.freeze({'center':db.constant(1),'distance':db.constant(0),'unused':bad})
        dc=k.certify_terminal_tube(dd,{},zrow,(-1,),**zopt)
        check('unused original '+op+' domain survives cancellation',not dc['excluded'] and dc['evaluation']['status']=='unresolved')
    for cap in ({'max_nodes':0},{'max_operations':0},{'max_rational_bits':32}):
        limited=k.certify_terminal_tube(dag,box,rows,dual,**options,**cap)
        check('resource cap retains entire cell '+str(cap),not limited['excluded'] and limited['status']=='unresolved')
    limited=k.certify_terminal_tube(dag,box,rows,dual,**options,max_polynomial_operations=0)
    check('collection cap uses whole grouped alternative',limited['program']['status']=='ready' and not limited['excluded'])
    broad=k.certify_terminal_tube(dag,box,rows,dual,**dict(options,speed_interval=(-1,1)))
    check('broad speed cover is retained when bound weak',not broad['excluded'])
    fallback=k.certify_terminal_tube(dag,box,rows,dual,**options,rotor_max_degree=0)
    check('rotor degree cap has complete validated fallback',fallback['rotor_cut']['norm_enclosure']['termination']=='degree_limit')

    for field,value in (('optical_source_binding_verified',True),('excluded',1),('weighted_rms_energy_budget',F(0)),('joint_functional_lower',F(10))):
        bad=deepcopy(cert);bad[field]=value
        check('reported '+field+' corruption rejected',not k.verify_terminal_tube(dag,box,rows,dual,bad,**options))
    changed=deepcopy(cert);changed['evaluation']['output_intervals'][k.COLLECTED]=(F(100),F(100))
    check('arithmetic result corruption rejected',not k.verify_terminal_tube(dag,box,rows,dual,changed,**options))
    changed=deepcopy(cert);changed['rotor_cut']['lower']=0
    check('rotor norm result corruption rejected',not k.verify_terminal_tube(dag,box,rows,dual,changed,**options))
    check('changed actual shared box rejected',not k.verify_terminal_tube(dag,{'q':(0,2)},rows,dual,cert,**options))
    check('changed actual dual rejected',not k.verify_terminal_tube(dag,box,rows,(1,-2,1),cert,**options))
    check('changed actual original sample count rejected',not k.verify_terminal_tube(dag,box,rows,dual,cert,**dict(options,original_sample_count=201)))
    check('changed actual speed cell rejected',not k.verify_terminal_tube(dag,box,rows,dual,cert,**dict(options,speed_interval=(-1,1))))
    check('changed actual axis multiplier rejected',not k.verify_terminal_tube(dag,box,rows,dual,cert,**dict(options,axis_multipliers=(2,0))))
    check('changed actual row-axis association rejected',not k.verify_terminal_tube(dag,box,tuple((j,1,c,d,m) for j,axis,c,d,m in rows),dual,cert,**options))

    paths=[
        'risley_lattice/terminal_tube_v17_2026_09_27.py',
        'paper/TERMINAL_TUBE_V17_2026_09_27.md',
        'experiments/terminal_tube_v17_2026_09_27.py',
        'risley_lattice/rotor_bernstein_2026_09_27.py',
        'risley_lattice/rotor_cell_exclusion.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'paper/T5_TERMINAL_ROTOR_REDUCTION_2026_09_17.md',
        'paper/TERMINAL_OUTPUT_BAND_V16_2026_09_27.md',
        'tmp/pdfs/global_inversion_2026_09_27/sources.json',
        'tmp/pdfs/global_inversion_2026_09_27/xnewton_2012.txt',
        'tmp/pdfs/global_inversion_2026_09_27/wrapper_2026.txt']
    result=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_pair_witnesses=pair_probes,independent_scalar_projection_probes=projection_probes,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        whole_cell_generic_lower=str(cert['weighted_residual_energy_lower']),
        original_rms_energy_budget=str(cert['weighted_rms_energy_budget']),
        exact_analytic_rotor_lower=str(F(5,2)-F(8,1000001)),
        grouped_joint_lower='-3/2',collected_joint_lower='5/2',
        every_pair_admits_shared_nuisance_and_rotor=True,
        implicit_graph_without_center_root=True,all15_generic_nuisance_inputs_vary=True,
        optical_source_binding_verified=False,optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0)
    path=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_tube_v17.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:result[name] for name in ('status','check_count','independent_pair_witnesses','independent_scalar_projection_probes','whole_cell_generic_lower','original_rms_energy_budget')},indent=2))


if __name__=='__main__':main()
