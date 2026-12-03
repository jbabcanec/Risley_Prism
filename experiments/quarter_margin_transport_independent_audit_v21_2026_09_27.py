"""Independent free scalar/abstract-row audit and symbolic-only source checks."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as S
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import quarter_margin_transport_v21_2026_09_27 as k
from risley_lattice import row_coupling_v20_2026_09_27 as old
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    q,R,c,s,T=S.symbols('q R c s T',real=True)
    a=q*c-T*s;b=q*c-R*s;v=q*s+R*c;delta=T-R;w=(R+v)/(1+c)
    numerator=S.together((w+delta)*b-w*a-delta*q).as_numer_denom()[0]
    check('free convex air-ray identity retains signed faces',S.rem(S.Poly(numerator,c),S.Poly(c*c+s*s-1,c)).as_expr()==0)
    check('native face sine bound has exact radical square witness',(2-4*F(13,50)**2)**2<3)
    check('native face cosine bound has exact radical square witness',(4*F(24,25)**2-2)**2<3)
    check('quarter branch gives preliminary positive forward vertical',F(1,2)*F(24,25)-F(7,8)*F(13,50)>F(1,4))
    check('inductive air cap preserves half vertical strictly',1-F(3,4)==F(1,4) and F(7,8)**2>F(3,4))
    check('native glass and quarter margins give stronger B and T floors',F(13,10)**2-F(3,4)==F(47,50)>F(24,25)**2)
    check('uniform Delta cap follows after squaring positive sides',F(29,16)**2-1<F(9,8)**2+2*F(9,8)*F(1,2))
    check('correlated tangent to glass vertical ratio stays below9over10',F(3,4)/F(47,50)<F(9,10)**2)
    qa=1+F(7,8)*F(13,50)/F(24,25);qs=F(29,16)/F(24,25)
    invM=qa*(1+F(7,8)*F(13,50)/F(1,2))
    fs=F(9,8)*(1+F(7,8)*F(13,50)/(F(24,25)*F(1,2)))
    K=F(9,8)/(F(24,25)*F(1,2)*F(1,2)**2)
    check('independent q derivative constants',qa==F(475,384)<F(5,4) and qs==F(725,384)<F(19,10))
    check('independent reciprocal gain constant',invM==F(1843,1024)<F(9,5))
    check('independent face response constant',fs==F(849,512)<F(5,3))
    check('correlated response over vertical cube',K==F(75,8))
    deriv=[(F(0),)*3];qderiv=[]
    for j in range(3):
        qderiv.append(tuple(F(5,4)*deriv[-1][i]+(F(19,10) if i==j else 0) for i in range(3)))
        deriv.append(tuple(F(9,5)*deriv[-1][i]+(F(5,3) if i==j else 0) for i in range(3)))
    check('independent triangular state sensitivity recurrence',qderiv[-1]==(F(15,4),F(25,12),F(19,10)))
    check('third-stage weights dominate every earlier stage',all(all(a<=b for a,b in zip(row,k.TUBE_WEIGHTS)) for row in qderiv))
    check('half-margin anchor has strict rational majorant',F(17,24)**2>F(1,2))
    check('first-loss reserve is strictly positive',F(3,4)-(F(17,24)+k.TUBE_RADIUS)**2==F(23,9216)>0)
    x=S.symbols('x');polys=(S.Rational(121,1024)*(S.Rational(69,100)+x)-(1-x)*x*x,
        S.Rational(4,25)*(S.Rational(69,100)+x)-x*(1-x)**2)
    for index,p in enumerate(polys):
        check('independent Sturm positivity for contact polynomial '+str(index),S.Poly(p,x).count_roots(0,1)==0 and p.subs(x,0)>0 and p.subs(x,1)>0)
    contactC=(1+F(9,10)*F(13,50))*(F(13,50)*(1+F(2,5))+F(11,32))
    contactD=F(13,50)*(1+F(13,50)*F(9,10)*F(3,4))
    check('C cap uses correlated B over T',1+F(9,10)*F(13,50)==F(617,500) and contactC<F(7,8))
    check('D cap retains cancellation rather than independent powers',contactD==F(30563,100000)<F(31,100))
    n,z=S.symbols('n z',positive=True);J=3*n*n/(n*n-z*z)**S.Rational(3,2)
    check('glass derivative decreases with index',S.simplify(S.diff(J,n)+3*n*(n*n+2*z*z)/(n*n-z*z)**S.Rational(5,2))==0)
    check('glass derivative increases with sine magnitude',S.simplify(S.diff(J,z)-9*z*n*n/(n*n-z*z)**S.Rational(5,2))==0)
    check('monotonic endpoint bound proves J below6',9*F(13,10)**4<36*F(47,50)**3)
    U=F(11,8);qbar=[F(285,32)/50]
    for _ in range(2):qbar.append(U*qbar[-1]+F(3,10)*F(7,4)+F(27,500))
    check('normalized native position bounds independently reconstructed',tuple(qbar)==(F(57,320),F(52731,64000),F(876489,512000)))
    check('glass displacement increment is safe',F(3,4)/F(47,50)<F(9,10)**2 and 3*F(9,10)/50==F(27,500))
    e=[F(0)]*4;ell=(F(3,10),F(3,10),F(1))
    for i in (3,2,1):e[i-1]=U**(3-i)*(U*6/50+F(9,5)*8*(ell[i-1]+F(31,100)*qbar[i-1]))+F(9,5)*e[i]
    bounds=tuple(K*U**(3-i)*(ell[i-1]+F(7,8)*qbar[i-1])+fs*e[i] for i in (1,2,3))
    exact=(F(3808220642163,40960000000),F(818937508419,16384000000),F(30694269,1310720))
    check('complete adjoint chain reproduces all three exact envelopes',bounds==exact)
    check('all rounded effective-sine derivative caps are strict',all(a<b for a,b in zip(bounds,k.UPPER)))
    check('new tube contains old sufficient tube',all(a<=b for a,b in zip(k.TUBE_WEIGHTS,old.TUBE_WEIGHTS)) and k.TUBE_RADIUS>old.TUBE_RADIUS)
    enlarged=dict(delta_intervals=((F(1,25),)*2,(0,0),(0,0)),distance=(50,200),native_fifteen=True,anchor_half=True)
    ec=k.coupling_cost(**enlarged)
    check('strictly new generic tube point previously unresolved',old.coupling_cost(**enlarged)['upper'] is None and ec['upper']==744)
    radius=k.TUBE_RADIUS/k.TUBE_WEIGHTS[0]
    edge={**enlarged,'delta_intervals':((radius,radius),(0,0),(0,0))}
    check('closed sufficient tube boundary retained',k.coupling_cost(**edge)['upper'] is not None)
    outside={**edge,'delta_intervals':((radius+F(1,10**9),)*2,(0,0),(0,0))}
    check('just outside needs another proof',k.coupling_cost(**outside)['upper'] is None)
    check('missing half anchor remains unresolved',k.coupling_cost(**{**enlarged,'anchor_half':False})['upper'] is None)
    check('missing native15 premise remains unresolved',k.coupling_cost(**{**enlarged,'native_fifteen':False})['upper'] is None)
    zero=dict(delta_intervals=((0,0),)*3,distance=(1,2))
    check('zero differences retain unconditional equality',k.coupling_cost(**zero)['lower']==k.coupling_cost(**zero)['upper']==0)
    ordered=dict(delta_intervals=((-F(1,1000),)*2,(0,0),(0,0)),distance=(50,200),native_fifteen=True,endpoints_half=True)
    check('older signed order bound survives tighter symmetric cost',k.coupling_cost(**ordered)['upper']==-F(1,62500))
    spec=dict(delta_intervals=((F(1,10000),)*2,(0,0),(0,0)),distance=(1,2),native_fifteen=True,anchor_half=True)
    keys=((0,0),(1,0),(2,0));data=(1,0,-1);pairs={(0,1):spec,(1,2):spec};flows=((0,1,1),(1,2,1))
    context=dict(sample_count=3,axis_rms=(F(4,5),0))
    proof=k.flow_certificate(keys,data,pairs,flows,**context);prior=old.flow_certificate(keys,data,pairs,flows,**context)
    check('new generic row cost excludes where old bound cannot',proof['excluded'] and not prior['excluded'])
    check('middle error cancels before original RMS support',proof['row_weights']==(1,0,-1) and proof['separate_axis_noise_squared']==(F(96,25),0))
    check('generic strict gap independently squared',proof['gap']==F(4907,2500) and proof['gap']**2>F(96,25))
    check('fresh generic flow replay',k.verify_flow_certificate(keys,data,pairs,flows,proof,**context))
    check('missing used edge never drops from proof',not k.flow_certificate(keys,data,{(0,1):spec},flows,**context)['excluded'])
    for field,value in (('excluded',1),('actual_optical_exclusion_proved',True),('aggregate_cost',F(0))):
        bad=deepcopy(proof);bad[field]=value
        check('typed replay rejects forged '+field,not k.verify_flow_certificate(keys,data,pairs,flows,bad,**context))
    check('foreign original sample count rejects replay',not k.verify_flow_certificate(keys,data,pairs,flows,proof,sample_count=4,axis_rms=(F(4,5),0)))
    check('exact Boolean premises required',refuses(lambda:k.coupling_cost(**{**spec,'anchor_half':1})))
    check('opposite axes cannot share a flow edge',refuses(lambda:k.flow_certificate(((0,0),(0,1)),(1,0),{(0,1):zero},((0,1,1),),sample_count=1,axis_rms=(0,0))))
    # Every actual numerical entry point is patched; only compilation/replay run.
    forbidden=AssertionError('Optical numerical entry point is forbidden')
    with patch.object(arithmetic,'evaluate_dag',side_effect=forbidden),patch.object(arithmetic,'verify_evaluation',side_effect=forbidden),\
         patch.object(carrier,'evaluate_dag',side_effect=forbidden),patch.object(carrier,'verify_evaluation',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden),patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden),\
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden),patch.object(Polynomial,'evaluate',side_effect=forbidden),\
         patch.object(k,'certify_quarter_source',side_effect=forbidden),patch.object(old,'certify_row_coupling_source',side_effect=forbidden):
        graph=build_reduced_transfer_graph(5);pairs2=(((4,1),(1,1)),((0,0),(3,0)))
        program=k.compile_quarter_source(graph,pairs2)
        check('distinct sparse five-sample original source compiles symbolically',program['status']=='ready')
        dec=program['declaration'];parent=program['parent_program']
        check('source replay authenticates new theorem and frozen parent',k.verify_quarter_source(graph,pairs2,program))
        check('all18 inputs and original exact clock retained',len(program['dag'].input_names)==18 and dec['sample_step']==F(1,20) and dec['sample_count']==5)
        check('new compiler preserves exact parent source domain prefix',program['dag']==parent['dag'])
        check('original selected row bindings retain sample axis and order',tuple((v['sample'],v['axis']) for v in dec['original_row_bindings'])==dec['row_keys'])
        check('new source declaration binds exact weights and caps',dec['tube_weights']==k.TUBE_WEIGHTS and dec['tube_radius']==k.TUBE_RADIUS and dec['upper']==k.UPPER)
        check('source retains unproved qualification and original restrictions',dec['data_qualification_verified'] is False and dec['original_constraints_remain_obligations'] is True)
        narrow=deepcopy(graph);narrow.rational_bounds[12]=(F(75),F(100));narrow.rational_bounds[5]=(F(-1,10),F(-1,20))
        narrow.equalities.append(Constraint('audit_extra_relation',Polynomial.variable(3)+Polynomial.variable(5),'eq'))
        restricted=k.compile_quarter_source(narrow,pairs2)
        check('narrowed physical coordinates remain in symbolic declaration',restricted['status']=='ready' and restricted['declaration']['candidate_input_bounds']['d_W']==(75,100) and restricted['declaration']['candidate_input_bounds']['a3']==(-F(1,10),-F(1,20)))
        check('extra source restrictions remain bound obligations',restricted['declaration']['original_constraints_remain_obligations'] and k.verify_quarter_source(narrow,pairs2,restricted) and not k.verify_quarter_source(graph,pairs2,restricted))
        bad=deepcopy(program);bad['declaration']['convex_air_margin_propagation']=1
        check('typed source semantic mutation rejected',not k.verify_quarter_source(graph,pairs2,bad))
        bad=deepcopy(program);bad['declaration']['upper']=(1,1,1)
        check('source theorem constant corruption rejected',not k.verify_quarter_source(graph,pairs2,bad))
        foreign=deepcopy(graph);foreign.dt=F(1,19)
        check('foreign source clock rejected',k.compile_quarter_source(foreign,pairs2)['status']=='unresolved')
        check('changed selected pair map rejects fresh replay',not k.verify_quarter_source(graph,tuple(reversed(pairs2)),program))
        check('symbolic source cap remains unresolved',k.compile_quarter_source(graph,pairs2,max_nodes=0)['status']=='unresolved')
    paths=('risley_lattice/quarter_margin_transport_v21_2026_09_27.py','paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md',
        'experiments/quarter_margin_transport_v21_2026_09_27.py','experiments/results/universal_attack_2026_09_27/quarter_margin_transport_v21.json',
        'paper/QUARTER_MARGIN_TRANSPORT_INDEPENDENT_AUDIT_V21_2026_09_27.md','experiments/quarter_margin_transport_independent_audit_v21_2026_09_27.py',
        'risley_lattice/row_coupling_v20_2026_09_27.py','paper/ROW_COUPLING_V20_2026_09_27.md',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md','paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        quarter_margin_tube_weights=list(map(str,k.TUBE_WEIGHTS)),quarter_margin_tube_radius=str(k.TUBE_RADIUS),
        unflattened_response_upper=list(map(str,k.UPPER)),independent_sturm_polynomials=2,
        source_symbolic_replay_verified=True,source_sample_count=5,source_nodes=program['node_count'],actual_source_numeric_API_executed=False,
        no_defect_found=True,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0)
    target=ROOT/'experiments/results/universal_attack_2026_09_27/quarter_margin_transport_independent_audit_v21.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','check_count','source_nodes','independent_sturm_polynomials')}))


if __name__=='__main__':main()
