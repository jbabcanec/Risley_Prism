"""Half-domain envelopes, generic row costs and source-only graph binding."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import global_half_row_transport_v22_2026_09_27 as k
from risley_lattice import quarter_margin_transport_v21_2026_09_27 as old
from risley_lattice import row_coupling_v20_2026_09_27 as older
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph,ReducedTransferGraph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    def refuses(fn):
        try:fn()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    # Exact whole-domain scalar comparisons, not evaluated physical states.
    statements=(
        ('half vertical rational floor',F(70,99)**2<F(1,2)),
        ('half glass and face normal rational floor',F(13,10)**2-F(1,2)==F(119,100)>F(109,100)**2),
        ('half correlated horizontal glass ratio',F(50,119)<F(13,20)**2),
        ('half root difference below one',1+2*F(70,99)>F(29,16)**2-1),
        ('incoming gain factor',1+F(13,20)*F(13,50)==F(1169,1000)),
        ('half inverse transfer gain below three halves',F(1169,1000)*F(63,50)==F(73647,50000)<F(3,2)),
        ('half face derivative',1+F(13,50)/F(24,25)==F(61,48)),
        ('half tangent face derivative',1/(F(24,25)*F(70,99)*F(1,2))==F(165,56)),
        ('half glass derivative correlation',3/F(109,100)*(1+F(13,20)**2)==F(1707,436)<4),
        ('half contact C',F(1169,1000)*F(2831,4000)==F(3309439,4000000)<F(5,6)),
        ('half contact D',F(13,50)*(1+F(13,50)*F(13,40))==F(28197,100000)<F(2,7)),
        ('half plate position normalization',3*F(13,20)/50==F(39,1000)),
        ('half inverse vertical cube',1/(F(70,99)*F(1,2))==F(99,35)),
        ('half full incoming tangent multiplier',F(3,2)*F(99,35)==F(297,70)))
    for name,value in statements:check(name,value)
    U=F(11,8);q=[F(57,320)]
    for _ in range(2):q.append(U*q[-1]+F(3,10)+F(39,1000))
    check('all native half-domain positions',q==[F(57,320),F(37371,64000),F(584649,512000)])
    e=[None,None,None,F(0)]
    for i in (3,2,1):
        ell=F(1) if i==3 else F(3,10)
        e[i-1]=U**(3-i)*(F(11,100)+F(297,70)*(ell+F(2,7)*q[i-1]))+F(3,2)*e[i]
    caps=tuple(F(165,56)*U**(3-i)*((F(1) if i==3 else F(3,10))+F(5,6)*q[i-1])+F(61,48)*e[i] for i in (1,2,3))
    check('original half angular adjoints',e==[F(10157280419,501760000),F(2880201973,250880000),F(719663153,125440000),F(0)])
    check('exact half derivative caps',caps==(F(205774584103,12042240000),F(3942968513,376320000),F(13189539,2293760)))
    check('rigorous rounded half caps',all(x<y for x,y in zip(caps,k.HALF_RESPONSE_UPPER)))
    clip=k.CLIP_COUPLING
    check('first global linear coefficient strict reserve',F(57,2)-(18+9*clip)==F(3,436)>0)
    check('second global linear coefficient strict reserve',18-(11+6*clip)==F(1,218)>0)
    # Full max envelope versus linear envelope is a free nonnegative identity.
    for vals in ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,2,3),(3,1,2)):
        dd=tuple(map(F,vals));sharp=18*dd[0]+11*dd[1]+6*max(dd[2],clip*(F(3,2)*dd[0]+dd[1]))
        check('free max to linear comparison '+str(vals),sharp<=sum(c*v for c,v in zip(k.GLOBAL_PAIR_UPPER,dd)))
    # Free complex algebra authenticates the return formula without any rotor.
    x,y=sp.symbols('x y',real=True);rr,ii=sp.Integer(0),sp.Integer(0)
    for lag in range(1,5):
        rr,ii=(x-1)+x*rr-y*ii,y+y*rr+x*ii
        check('free lag recurrence '+str(lag),sp.expand(rr+sp.I*ii-((x+sp.I*y)**lag-1))==0)
    rr,ii,bx,by=sp.symbols('rr ii bx by',real=True)
    basis=sp.groebner([(1+rr)**2+ii**2-1,bx**2+by**2-1],rr,ii,bx,by)
    paired=(bx*rr-by*ii)**2+(by*rr+bx*ii)**2
    check('paired unit difference energy independent of phase',basis.reduce(sp.expand(paired+2*rr))[1]==0)
    h=sp.symbols('h',real=True);cm1=-2*h*h/(1+h*h);si=2*h/(1+h*h)
    check('rational unit step identity',sp.cancel((1+cm1)**2+si**2-1)==0)
    check('return square nonnegative identity',sp.cancel(-cm1/2-h*h/(1+h*h))==0)
    # Unrelated generic inequalities, never an optical data record.
    spec=dict(delta_intervals=((F(1,5),)*2,(-F(1,5),)*2,(0,0)),distance=(1,2),native_fifteen=True,endpoints_half=True)
    result=k.global_pair_cost(**spec)
    check('global mixed pair outside old tube receives finite cost',result['upper'] is not None and old.coupling_cost(**spec)['upper'] is None)
    check('sharp max cost retained',result['upper']==2*(F(29,5)+3*clip))
    check('one anchor does not grant global extension',k.global_pair_cost(**{**spec,'endpoints_half':False,'anchor_half':True})['upper'] is None)
    check('unknown native angles do not grant global extension',k.global_pair_cost(**{**spec,'native_fifteen':False})['upper'] is None)
    check('exact duplicates keep universal zero cost',k.global_pair_cost(((0,0),)*3,(1,2))['upper']==0)
    keys=((0,0),(1,0));values=(30,0);pair_specs={(0,1):spec};flows=((0,1,1),);ctx=dict(sample_count=2,axis_rms=(1,0))
    proof=k.flow_certificate(keys,values,pair_specs,flows,**ctx)
    check('global generic cost excludes previously unresolved flow',proof['excluded'] and not old.flow_certificate(keys,values,pair_specs,flows,**ctx)['excluded'])
    check('one original RMS support preserved',proof['separate_axis_noise_squared']==(4,0))
    check('fresh global cost replay',k.verify_flow_certificate(keys,values,pair_specs,flows,proof,**ctx))
    check('caller Boolean premise aliases rejected',refuses(lambda:k.global_pair_cost(**{**spec,'endpoints_half':1})))
    bad=deepcopy(proof);bad['excluded']=1
    check('typed proof corruption rejected',not k.verify_flow_certificate(keys,values,pair_specs,flows,bad,**ctx))
    check('generic exclusion has no optical provenance',proof['actual_optical_exclusion_proved'] is False)
    def forbidden(*args,**kwargs):raise AssertionError('Numerical optical source or rotor entry point forbidden')
    blocked=((arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),(extension,'evaluate_dag'),
        (extension,'enclose_extension_coefficients'),(ReducedTransferGraph,'evaluate'),
        (ReducedTransferGraph,'witness_from_theta'),(ReducedTransferGraph,'observation_constraints'),(Polynomial,'evaluate'),
        (old,'certify_quarter_source'),(older,'certify_row_coupling_source'),(k,'certify_global_half_source'),
        (k,'certify_phase_free_source'),(k,'verify_global_half_certificate'),(k,'verify_phase_free_certificate'))
    with ExitStack() as stack:
        for owner,name in blocked:stack.enter_context(patch.object(owner,name,forbidden))
        graph=build_reduced_transfer_graph(5);original=flat._fingerprint(graph)
        pairs=(((0,0),(4,0)),((3,1),(1,1)))
        program=k.compile_global_half_source(graph,pairs)
        check('original global pair source compiles symbolically',program['status']=='ready')
        check('global source and fresh theorem replay',k.verify_global_half_source(graph,pairs,program))
        check('global source retains original full operation prefix',program['dag']==program['parent_program']['dag'])
        check('global source binds two qualified endpoints and no tube',program['declaration']['both_half_endpoints_required_for_global_bound'] and not program['declaration']['global_bound_requires_small_tube'])
        edges=((0,2,1),(2,4,2),(1,3,1));paired=k.compile_phase_free_source(graph,edges)
        check('original phase-free source compiles without numerical APIs',paired['status']=='ready')
        dec=paired['declaration']
        check('original graph remains unchanged',flat._fingerprint(graph)==original)
        check('phase-free source preserves all18 and actual clock',len(paired['dag'].input_names)==18 and dec['sample_step']==F(1,20) and dec['sample_count']==5)
        check('phase-free source preserves complete parent prefix',paired['dag'].nodes[:dec['original_prefix_nodes']]==paired['parent_program']['dag'].nodes)
        check('each selected sample requires both original axes',set(dec['row_keys'])=={(i,a) for i in range(5) for a in (0,1)})
        check('same lag shares exact return expressions',len(set(name for row in dec['return_bindings'] for name in row['return_outputs']))==3)
        check('return ancestry eliminates phases amplitudes and hardware',all(set(v)=={'h'+name.split(':')[-1]} for name,v in dec['return_dependencies'].items()))
        check('amplitude ancestry retains individual signed wedge chart',all(set(v)=={'a'+name.split(':')[-1]} for name,v in dec['amplitude_dependencies'].items()))
        check('fresh paired-source replay',k.verify_phase_free_source(graph,edges,paired))
        check('edge weight mutation rejects source replay',not k.verify_phase_free_source(graph,((0,2,2),(2,4,2),(1,3,1)),paired))
        bad=deepcopy(paired);bad['declaration']['return_clamp_exact_on_unit_source']=1
        check('typed return identity mutation rejected',not k.verify_phase_free_source(graph,edges,bad))
        bad=deepcopy(paired);bad['declaration']['global_pair_upper']=(1,1,1)
        check('forged physical global cap rejected',not k.verify_phase_free_source(graph,edges,bad))
        foreign=deepcopy(graph);foreign.dt=F(1,19)
        check('foreign original clock retained as unresolved',k.compile_phase_free_source(foreign,edges)['status']=='unresolved')
        check('reverse duplicate graph edge rejected',k.compile_phase_free_source(graph,((0,2,1),(2,0,1)))['status']=='unresolved')
        check('partial graph under resource cap is unresolved',k.compile_phase_free_source(graph,edges,max_nodes=1)['status']=='unresolved')
        check('symbolic paired source does not certify observations',dec['data_qualification_verified'] is False and paired['actual_optical_exclusion_proved'] is False)
    paths=('risley_lattice/global_half_row_transport_v22_2026_09_27.py','experiments/global_half_row_transport_v22_2026_09_27.py',
        'paper/HALF_MARGIN_RESPONSE_V22_2026_09_27.md','paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md',
        'risley_lattice/phase_free_graph_energy_v22_2026_09_27.py','risley_lattice/quarter_margin_transport_v21_2026_09_27.py',
        'paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md','paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,half_response_upper=list(map(str,k.HALF_RESPONSE_UPPER)),
        exact_half_response_upper=list(map(str,caps)),global_pair_upper=list(map(str,k.GLOBAL_PAIR_UPPER)),clip_coupling=str(clip),
        pair_source_nodes=program['node_count'],phase_free_source_nodes=paired['node_count'],phase_free_source_samples=5,
        return_dependencies_only_individual_speed=True,original_all18_source_preserved=True,
        numerical_source_wrappers_executed=False,physical_existence_proved=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/global_half_row_transport_v22.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','check_count','pair_source_nodes','phase_free_source_nodes')}))


if __name__=='__main__':main()
