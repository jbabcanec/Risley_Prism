"""Free identities, scalar envelopes, generic rows, symbolic original source only."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import row_coupling_v20_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import affine_baseline_support_v19_2026_09_27 as source
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph,ReducedTransferGraph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    def refuses(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    # Free polynomial identities with no optical parameter substituted.
    q,T,R,c,s=sp.symbols('q T R c s',nonzero=True)
    a,B=q*c-T*s,q*s+T*c;b,v=q*c-R*s,q*s+R*c
    M=B*R/(v*T);fs=v*(T-R)/(c*R)
    circles=sp.groebner([c*c+s*s-1,q*q+R*R-1],c,q,s,R,T)
    def ident(name,expr):
        numerator=sp.cancel(expr).as_numer_denom()[0]
        check(name,circles.reduce(sp.expand(numerator))[1]==0)
    ident('incoming rotation gives q',a*c+B*s-q)
    ident('incoming rotation gives T',B*c-a*s-T)
    ident('outgoing direction remains unit',b*b+v*v-1)
    ident('correlated inverse transfer factors',(c-a*s/B)*(c+q*s/R)-1/M)
    ident('root tangent wedge derivative retains vertical cancellation',fs/v**3-(T-R)/(c*R*v*v))
    oldD=s*(T-R)*(c/T+q*q*v*(T+R)/T**3)
    newD=s*(c*(1-(T*T+q*q)*(R/T)**3)+s*(T*T-R*R)*(q/T)**3)
    ident('alternative incoming contact identity',oldD-newD)
    qa,nn=sp.symbols('qa nn')
    check('T squared dominates n squared R squared SOS',sp.expand(nn**2-qa**2-nn**2*(1-qa**2)-(nn**2-1)*qa**2)==0)
    # Scalar prior-wide comparisons, never an optical state evaluation.
    comparisons=(('native glass endpoints',F(1.3)>F(13,10) and F(1.8)<F(29,16)),
        ('face cosine',(F(24,25))**2+F(13,50)**2<1),
        ('glass root',F(13,10)**2-1>F(4,5)**2),
        ('unconditional glass face normal',F(4,5)*F(24,25)-F(13,50)==F(127,250)),
        ('quarter-margin T floor',F(13,10)**2-1+F(1,4)>F(24,25)**2),
        ('quarter q cap',F(3,4)<F(7,8)**2),
        ('positive forward vertical',F(1,2)*F(24,25)-F(7,8)*F(13,50)==F(101,400)>F(1,4)),
        ('inverse gain below two',F(53,40)*F(291,200)==F(15423,8000)<2),
        ('q incoming derivative',F(53,40)<F(4,3)),
        ('q face derivative',F(29,16)/F(24,25)<2),
        ('face derivative',F(21,16)/(F(24,25)*F(1,2))==F(175,64)<3),
        ('correlated tangent face derivative',F(21,16)/(F(24,25)*F(1,2)*F(1,4)**2)==F(175,4)),
        ('contact C',F(5,4)*(F(13,50)+F(25,48))<1),
        ('contact D',F(13,50)*(1+F(13,50)*F(5,4))==F(689,2000)<F(7,20)),
        ('contact D reciprocal root',F(13,10)**2-1>F(4,5)**2),
        ('glass position derivative',3*F(29,16)**2/F(4,5)**3<20),
        ('bootstrap initial strict cap',F(1,2)<F(71,100)**2),
        ('bootstrap barrier',F(71,100)+F(3,20)==F(43,50) and F(43,50)**2<F(3,4)))
    for name,value in comparisons:check(name,value)
    U=F(11,8);qbar=[F(5,32)+F(3,40)]
    for _ in range(2):qbar.append(U*qbar[-1]+F(6,5)+F(3,40))
    check('native source normalization',(5+6*F(15,32))/50==F(5,32))
    check('all three normalized position envelopes',qbar==[F(37,160),F(2039,1280),F(7097,2048)])
    e=[None,None,None,F(0)]
    for i in (3,2,1):
        ell=F(1) if i==3 else F(3,10)
        e[i-1]=U**(3-i)*(F(11,20)+128*(ell+F(7,20)*qbar[i-1]))+2*e[i]
    caps=tuple(F(175,4)*U**(3-i)*((F(1) if i==3 else F(3,10))+qbar[i-1])+F(175,64)*e[i] for i in (1,2,3))
    check('exact correlated adjoint constants',caps==tuple(F(n,8192) for n in (16471777,7289905,1600375)))
    check('rounded unflattened response constants',all(a<b for a,b in zip(caps,k.UPPER)))
    # A formal complex multiplier, unrelated to any instantiated rotor.
    x,y=sp.symbols('x y',real=True);re,im=sp.Integer(0),sp.Integer(0)
    for lag in range(1,7):
        re,im=(x-1)+x*re-y*im,y+y*re+x*im
        check('free lag factor identity '+str(lag),sp.expand(re+sp.I*im-((x+sp.I*y)**lag-1))==0)
    h=sp.symbols('h',real=True)
    den=1+h*h;cm1=-2*h*h/den;si=2*h/den
    check('exact step unit identity',sp.cancel((1+cm1)**2+si**2-1)==0)
    check('symbolic zero-speed factors',sp.Poly(sp.cancel(cm1).as_numer_denom()[0],h).coeff_monomial(1)==0 and sp.Poly(sp.cancel(si).as_numer_denom()[0],h).coeff_monomial(1)==0)
    base_x,base_y,dr,di=sp.symbols('base_x base_y dr di')
    check('complex base times lag difference orientation',sp.expand((base_x+sp.I*base_y)*(dr+sp.I*di)-(base_x*dr-base_y*di)-sp.I*(base_y*dr+base_x*di))==0)
    # Generic exact costs; flags remain explicit unproved caller premises.
    duplicate=dict(delta_intervals=((0,0),)*3,distance=(2,3))
    equal=k.coupling_cost(**duplicate)
    check('generic identical states need no angle or margin premise',equal['lower']==equal['upper']==0)
    near=dict(delta_intervals=((F(1,1000),F(1,1000)),(-F(1,1000),-F(1,1000)),(0,0)),distance=(2,3),native_fifteen=True,anchor_half=True)
    cost=k.coupling_cost(**near)
    check('mixed near-row cost has both directions',cost['upper']==F(8703,1000) and cost['lower']==-F(8703,1000))
    check('half endpoint alone does not authorize arbitrary mixed path',k.coupling_cost(**{**near,'delta_intervals':((1,1),(-1,-1),(0,0)),'endpoints_half':True})['upper'] is None)
    check('missing anchor cannot authorize a near cost',k.coupling_cost(**{**near,'anchor_half':False})['upper'] is None)
    check('missing native15 cannot authorize a near cost',k.coupling_cost(**{**near,'native_fifteen':False})['upper'] is None)
    boundary=k.coupling_cost(((F(3,160),F(3,160)),(0,0),(0,0)),(2,3),native_fifteen=True,anchor_half=True)
    check('closed tube test boundary retained',boundary['tube_size']==k.TUBE_RADIUS and boundary['upper'] is not None)
    ordered=k.coupling_cost(((-1,-F(1,2)),(-F(1,2),0),(0,0)),(2,3),native_fifteen=True,endpoints_half=True)
    check('ordered fifteen directional bound survives outside tube',ordered['upper']==-F(1,3125) and ordered['lower'] is None)
    refuses('bool-like premise alias refused',lambda:k.coupling_cost(**{**near,'anchor_half':1}))
    refuses('nonpositive distance refused',lambda:k.coupling_cost(((0,0),)*3,(0,3)))
    generic_comparisons=0
    for signs in product((-1,0,1),repeat=3):
        inc=tuple(F(v,1000) for v in signs)
        cc=k.coupling_cost(tuple((v,v) for v in inc),(2,3),native_fifteen=True,anchor_half=True)
        for slopes in product(*[(-v,v) for v in k.UPPER]):
            change=3*sum((v*t for v,t in zip(slopes,inc)),F(0))
            assert cc['lower']<=change<=cc['upper'];generic_comparisons+=1
    check('216 unrelated linear slope comparisons',generic_comparisons==216)
    # A stationary abstract row-gain cone admits(1,2), exact state equality does not.
    rows=((0,0),(1,0));values=(F(1),F(2));specs={(1,0):duplicate};flows=((1,0,F(1)),)
    check('independent generic row gains admit nonconstant values',all(1<=v<=2 for v in values))
    repair=k.flow_certificate(rows,values,specs,flows,sample_count=2,axis_rms=(0,0))
    check('same-state coupling excludes stationary false fit',repair['excluded'] and repair['aggregate_cost']==0)
    check('fresh generic replay',k.verify_flow_certificate(rows,values,specs,flows,repair,sample_count=2,axis_rms=(0,0)))
    zero=k.flow_certificate(rows,(1,1),specs,flows,sample_count=2,axis_rms=(0,0))
    check('compatible constant generic record retained',not zero['excluded'])
    rows2=((0,0),(1,0),(0,1),(1,1));specs2={(1,0):duplicate,(3,2):duplicate};flows2=((1,0,3),(3,2,4))
    noise=k.flow_certificate(rows2,(0,1,0,1),specs2,flows2,sample_count=2,axis_rms=(F(1,2),F(1,2)))
    check('separate axis strict noise boundary',noise['gap']==7 and noise['separate_axis_noise_squared']==(9,16) and not noise['excluded'])
    check('two-axis noise strict violation excludes',k.flow_certificate(rows2,(0,1,0,2),specs2,flows2,sample_count=2,axis_rms=(F(1,2),F(1,2)))['excluded'])
    check('negative gap survives squared test',not k.flow_certificate(rows2,(0,-1,0,-2),specs2,flows2,sample_count=2,axis_rms=(0,0))['excluded'])
    chain=k.flow_certificate(((0,0),(1,0),(2,0)),(0,0,1),{(2,1):duplicate,(1,0):duplicate},((2,1,1),(1,0,1)),sample_count=3,axis_rms=(1,0))
    check('flow divergence cancels middle-row noise',chain['row_weights']==(-1,0,1) and chain['separate_axis_noise_squared']==(6,0))
    check('missing required edge remains unresolved',not k.flow_certificate(rows,values,{},flows,sample_count=2,axis_rms=(0,0))['excluded'])
    bad=deepcopy(repair);bad['excluded']=1
    check('typed certificate replay rejects bool alias',bad==repair and not k.verify_flow_certificate(rows,values,specs,flows,bad,sample_count=2,axis_rms=(0,0)))
    check('changed row values reject replay',not k.verify_flow_certificate(rows,(1,3),specs,flows,repair,sample_count=2,axis_rms=(0,0)))
    check('changed original sample count rejects replay',not k.verify_flow_certificate(rows,values,specs,flows,repair,sample_count=3,axis_rms=(0,0)))
    refuses('pair-spec Boolean index alias refused',lambda:k.flow_certificate(rows,values,{(True,0):duplicate},flows,sample_count=2,axis_rms=(0,0)))
    refuses('cross-axis flow refused',lambda:k.flow_certificate(((0,0),(1,1)),values,specs,flows,sample_count=2,axis_rms=(0,0)))
    check('generic exclusion cannot assert optical provenance',repair['source_binding_verified'] is False and repair['actual_optical_exclusion_proved'] is False)

    def forbidden(*a,**kw):raise AssertionError('Numerical optical/rotor/observation API forbidden')
    blocked=((arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),(extension,'evaluate_dag'),(extension,'enclose_extension_coefficients'),
        (ReducedTransferGraph,'evaluate'),(ReducedTransferGraph,'witness_from_theta'),(ReducedTransferGraph,'observation_constraints'),(Polynomial,'evaluate'),
        (source,'certify_affine_baseline_source'),(k,'certify_row_coupling_source'),(k,'verify_row_coupling_certificate'))
    with ExitStack() as stack:
        for owner,name in blocked:stack.enter_context(patch.object(owner,name,forbidden))
        graph=build_reduced_transfer_graph(4);original=flat._fingerprint(graph)
        pairs=(((3,0),(0,0)),((0,0),(3,0)),((2,1),(1,1)))
        compiled=k.compile_row_coupling_source(graph,pairs)
        check('actual-source symbolic compilation succeeds',compiled['status']=='ready')
        dec=compiled['declaration']
        check('original graph remains unchanged',flat._fingerprint(graph)==original)
        check('actual source retains18 inputs and exact clock',len(compiled['dag'].input_names)==18 and dec['sample_step']==F(1,20) and dec['sample_count']==4)
        check('entire original domain carrier prefix retained',compiled['dag'].nodes[:dec['original_prefix_nodes']]==compiled['carrier']['dag'].nodes)
        check('actual ordered pairs and no auxiliary target rows',dec['pairs']==pairs and dec['row_keys']==((3,0),(0,0),(2,1),(1,1)))
        check('actual original output indices retained',all(v['actual_output_index']==graph.output_indices[v['sample']][v['axis']] for v in dec['original_row_bindings']))
        check('all selected source differences use only nine face-rotor inputs',all(set(v)<={p+str(j) for p in ('a','h','p') for j in (1,2,3)} for v in dec['dependencies'].values()))
        check('both pair orientations preserve exact time lag',tuple((v['lag'],v['orientation']) for v in dec['bindings'])==((3,1),(3,-1),(1,1)))
        check('fresh source replay succeeds',k.verify_row_coupling_source(graph,pairs,compiled))
        check('caller pair order is bound',not k.verify_row_coupling_source(graph,tuple(reversed(pairs)),compiled))
        bad=deepcopy(compiled);bad['declaration']['tube_radius']=F(1)
        check('source margin claim corruption rejected',not k.verify_row_coupling_source(graph,pairs,bad))
        bad=deepcopy(compiled);bad['declaration']['all18_coordinates_retained']=1
        check('source bool alias corruption rejected',bad==compiled and not k.verify_row_coupling_source(graph,pairs,bad))
        changed=deepcopy(graph);changed.dt=F(1,19)
        check('source clock change rejected',k.compile_row_coupling_source(changed,pairs)['status']=='unresolved')
        narrow=deepcopy(graph);narrow.rational_bounds[5]=(F(-1,5),F(-1,10));narrow.rational_bounds[12]=(60,90)
        nc=k.compile_row_coupling_source(narrow,pairs)
        check('narrowed nonzero wedge and unknown distance retained',nc['status']=='ready' and nc['declaration']['candidate_input_bounds']['a3']==(F(-1,5),F(-1,10)) and nc['declaration']['candidate_input_bounds']['d_W']==(60,90))
        capped=k.compile_row_coupling_source(graph,pairs,max_nodes=1)
        check('resource failure exposes no partial source program',capped['status']=='unresolved' and capped['dag'] is None)
        check('symbolic source does not assert a physical row guard',dec['data_qualification_verified'] is False and compiled['actual_optical_exclusion_proved'] is False)
        mutated=deepcopy(graph);basecompile=source.compile_affine_baseline_source
        def change_after_carrier(*a,**kw):
            result=basecompile(*a,**kw);mutated.rational_bounds[13]=(3,15);return result
        with patch.object(source,'compile_affine_baseline_source',side_effect=change_after_carrier):result=k.compile_row_coupling_source(mutated,pairs)
        check('source mutation after carrier authentication rejected',result['status']=='unresolved' and 'changed' in result['reason'].lower())

    paths=('risley_lattice/row_coupling_v20_2026_09_27.py','paper/ROW_COUPLING_V20_2026_09_27.md','experiments/row_coupling_v20_2026_09_27.py',
        'risley_lattice/affine_baseline_support_v19_2026_09_27.py','risley_lattice/shared_flat_baseline_v18_2026_09_27.py',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md','paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md','paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,generic_linear_comparisons=generic_comparisons,
        tube_weights=list(map(str,k.TUBE_WEIGHTS)),tube_radius=str(k.TUBE_RADIUS),absolute_response_upper=list(map(str,k.UPPER)),
        exact_response_upper=list(map(str,caps)),symbolic_source_nodes=compiled['node_count'],symbolic_source_samples=4,symbolic_source_pairs=3,
        numerical_source_wrapper_executed=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        corrected_replay_issue='Tuple-key input maps are now stored as deterministic tuple entries; exact integer key validation rejects Boolean aliases. Author and independent controls caught the initial incompatible serializer.',
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/row_coupling_v20.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),generic_linear_comparisons=generic_comparisons,symbolic_source_nodes=compiled['node_count'])))


if __name__=='__main__':main()
