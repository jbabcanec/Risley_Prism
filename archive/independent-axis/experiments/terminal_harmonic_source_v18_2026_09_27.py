"""Generic harmonic controls and actual-source symbolic compilation only."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_harmonic_source_v18_2026_09_27 as source
from risley_lattice import terminal_harmonic_sharp_v18_2026_09_27 as cut
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as carrier
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,ArithmeticError):check(name,True)
        else:check(name,False)
    h,p,C,U,c,s=S.symbols('h p C U c s',real=True)
    c0=(1-p*p)/(1+p*p);s0=2*p/(1+p*p)
    cs=(1-h*h)/(1+h*h);ss=2*h/(1+h*h)
    check('free phase pair is unit',S.cancel(c0*c0+s0*s0-1)==0)
    check('free step pair is unit',S.cancel(cs*cs+ss*ss-1)==0)
    check('free recurrence preserves product of squared norms',S.expand((c*C-s*U)**2+(s*C+c*U)**2-(c*c+s*s)*(C*C+U*U))==0)
    check('sharper gains are exact',cut.LOWER_GAIN==F(8337,88000) and cut.UPPER_GAIN==6)
    check('new lower gain improvement exact',cut.LOWER_GAIN/F(1173,88000)==F(2779,391))
    # Pure scalar chart/envelope controls: no optical state or record.
    check('rational interior tangent is inside15',source.tangent_within_fifteen(F(1,4)))
    check('rational exterior tangent is outside15',not source.tangent_within_fifteen(F(27,100)))
    check('tangent cap sign symmetric',source.tangent_within_fifteen(-F(1,4)))
    check('squared cap cannot admit wrong square-root branch',not source.tangent_within_fifteen(4))
    check('generic exact positive chart image',source.sine_amplitude_covers_tangent((F(3,4),F(3,4)),(F(3,5),F(3,5)),1))
    check('generic exact negative chart image',source.sine_amplitude_covers_tangent((-F(3,4),-F(3,4)),(F(3,5),F(3,5)),-1))
    check('overly high amplitude floor refused',not source.sine_amplitude_covers_tangent((0,F(3,4)),(F(1,100),1),1))
    check('overly low amplitude ceiling refused',not source.sine_amplitude_covers_tangent((0,F(3,4)),(0,F(59,100)),1))
    check('zero belongs to both closed sectors',all(source.sine_amplitude_covers_tangent((0,0),(0,0),eps) for eps in (-1,1)))
    check('crossing interval requires two intersections',all(not source.sine_amplitude_covers_tangent((-F(1,10),F(1,10)),(0,1),eps) for eps in (-1,1)))
    reject('Boolean sector refused',lambda:source.sine_amplitude_covers_tangent((0,1),(0,1),True))
    reject('floating tangent refused',lambda:source.tangent_within_fifteen(0.25))
    # A generic scalar band with deliberately nonphysical negative data values.
    d=14*(F(17501,25984)+7)
    check('abstract RMS slack equality admitted',source.margin_gate(-5,1,4,d))
    check('abstract RMS strict failure refused',not source.margin_gate(-5,F(1001,1000),4,d))
    check('original record count matters in scalar gate',not source.margin_gate(-5,1,5,d))
    reject('Boolean record count refused',lambda:source.margin_gate(-5,1,True,d))

    # An unrelated generic correlation polynomial with a common radical.
    b=arithmetic.ExpressionBuilder();h=b.input('h');d=b.input('d');g=b.input('g')
    px=b.input('px');py=b.input('py');radical=(1+h.square()).sqrt()
    P=(d+g+px+py)*radical-d*radical-g*radical-px*radical-py*radical-1
    dag=b.freeze({'P':P})
    box={'h':(-3,4),'d':(1,3),'g':(-2,5),'px':(-3,3),'py':(-4,4)}
    args=dict(correlation_output='P',affine_names=('d','g','px','py'),distance_name='d',
        amplitude_interval=(0,F(1,2)),sector=1,selected_samples=(0,7),original_sample_count=200,
        axis_rms=(F(49,1000),F(0)))
    proof=cut.certify_terminal_harmonic(dag,box,**args)
    check('generic common-expression gap excludes',proof['status']=='ready' and proof['relaxation_excluded'])
    check('collection preserves exact cancellation',proof['gap_lower_bounds'][cut.LOWER_GAP]==1)
    check('all four affine corners are checked',all(len(v['corner_lower_bounds'])==16 for v in proof['variant_certificates'] if v['status']=='ready'))
    check('generic original-N noise preserved',proof['context']['noise_squared']==F(2401,2500))
    check('generic fresh replay',cut.verify_terminal_harmonic(dag,box,proof,**args))
    check('closed noise equality survives',not cut.certify_terminal_harmonic(dag,box,**{**args,'axis_rms':(F(1,20),0)})['relaxation_excluded'])
    check('opposite generic sector survives',not cut.certify_terminal_harmonic(dag,box,**{**args,'sector':-1})['relaxation_excluded'])
    check('zero generic amplitude tested against same residual',cut.certify_terminal_harmonic(dag,box,**{**args,'sector':-1,'amplitude_interval':(0,0)})['relaxation_excluded'])
    check('no complete corner variant remains unresolved',cut.certify_terminal_harmonic(dag,box,**args,max_corner_variants=0)['status']=='unresolved')
    bad=deepcopy(proof);bad['relaxation_excluded']=False
    check('generic verdict corruption refused',not cut.verify_terminal_harmonic(dag,box,bad,**args))
    check('generic original count rebound',not cut.verify_terminal_harmonic(dag,box,proof,**{**args,'original_sample_count':201}))
    nonlinear=cut.certify_terminal_harmonic(b.freeze({'P':d*g}),box,**args)
    check('nonaffine corner proposal refused',nonlinear['status']=='unresolved' and not nonlinear['relaxation_excluded'])
    bb=arithmetic.ExpressionBuilder();hh=bb.input('h')
    for name in ('d','g','px','py'):bb.input(name)
    domain=bb.freeze({'P':bb.constant(-1),'unused':(hh-2).sqrt()})
    check('unused source domain cannot be discarded',cut.certify_terminal_harmonic(domain,box,**args)['status']=='unresolved')
    check('generic certificate makes no optical claim',not proof['actual_optical_exclusion_proved'] and not proof['optical_association_verified'])

    forbidden=AssertionError('Numerical optical, rotor or observation operation forbidden')
    with patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(carrier,'evaluate_dag',side_effect=forbidden), \
         patch.object(carrier,'verify_evaluation',side_effect=forbidden), \
         patch.object(carrier,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(cut,'certify_terminal_harmonic',side_effect=forbidden), \
         patch.object(source,'certify_harmonic_source',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);fingerprint=source._fingerprint(graph)
        compiled=source.compile_harmonic_source(graph)
        check('actual source compiles without any numerical operation',compiled['status']=='ready')
        check('source unchanged by symbolic compilation',source._fingerprint(graph)==fingerprint)
        check('symbolic source replays freshly',source.verify_harmonic_source(graph,compiled))
        decl=compiled['declaration']
        check('all eighteen original inputs retained',len(decl['physical_input_names'])==18 and set(decl['physical_input_names'])==set(flat.INPUT_NAMES))
        check('only paired formal data are added',len(compiled['dag'].input_names)==22 and len(decl['row_bindings'])==4)
        check('original count clock and paired order retained',decl['original_sample_count']==2 and decl['sample_step']==F(1,20) and decl['row_keys']==((0,0),(0,1),(1,0),(1,1)))
        check('unpolarized declaration prevents double sector sign',decl['correlation_is_unpolarized'] is True)
        check('all native physical bounds match flat carrier',decl['physical_input_bounds']==compiled['reference']['declaration']['physical_input_bounds'])
        check('original source domains retained as complete prefix',compiled['dag'].nodes[:len(compiled['reference']['dag'].nodes)]==compiled['reference']['dag'].nodes)
        check('amplitude coordinate is explicitly sine of tangent chart',decl['amplitude_coordinate']=='abs(a3)/sqrt(1+a3^2); a3 is original tangent coordinate')
        check('source symbolic binding has no recovery or existence verdict',not decl['physical_existence_proved'] and not decl['full_prior_coverage_proved'])
        outputs=dict(compiled['dag'].outputs)
        check('exact correlation output declared',source.CORRELATION in outputs)
        refs=flat.input_ancestors(compiled['dag'],tuple(v['reference_output'] for v in decl['row_bindings']))
        check('terminal amplitude and rotor absent from references',all(not set(v)&{'h3','p3','a3'} for v in refs.values()))
        sparse=source.compile_harmonic_source(graph,selected_samples=(1,))
        check('sparse sample compiles with two formal rows',sparse['status']=='ready' and len(sparse['declaration']['row_bindings'])==2)
        check('sparse binding requires caller-owned sample context',source.verify_harmonic_source(graph,sparse,selected_samples=(1,)) and not source.verify_harmonic_source(graph,sparse))
        for samples in ((0,0),(True,),(-1,),(2,),()):
            check('malformed selected samples refused '+repr(samples),source.compile_harmonic_source(graph,selected_samples=samples)['status']=='unresolved')
        check('symbolic cap cannot emit partial source',source.compile_harmonic_source(graph,max_nodes=0)['dag'] is None)
        for name,value in (('correlation_is_unpolarized',1),('wedge_cap_degrees',7),('original_sample_count',3)):
            altered=deepcopy(compiled);altered['declaration'][name]=value
            check('declaration corruption refused '+name,not source.verify_harmonic_source(graph,altered))
        altered=deepcopy(compiled);altered['declaration']['row_bindings'][0]['target_input']='forged'
        check('formal observation mapping rebound',not source.verify_harmonic_source(graph,altered))
        altered_graph=deepcopy(graph);altered_graph.dt=F(1,19)
        check('foreign clock refused before source use',source.compile_harmonic_source(altered_graph)['status']=='unresolved')
        full=source.compile_harmonic_source(build_reduced_transfer_graph(200))
        check('full200 actual source compiles without evaluation',full['status']=='ready')
        check('full200 formal rows and physical inputs complete',len(full['dag'].input_names)==418 and len(full['declaration']['row_bindings'])==400 and full['declaration']['original_sample_count']==200)
        check('full200 compiler counters remain zero',all(full[n]==0 for n in ('optical_numerical_evaluations','physical_rotor_numerical_evaluations','observations_instantiated')))

    paths=['risley_lattice/terminal_harmonic_source_v18_2026_09_27.py',
        'risley_lattice/terminal_harmonic_sharp_v18_2026_09_27.py',
        'experiments/terminal_harmonic_source_v18_2026_09_27.py',
        'paper/TERMINAL_HARMONIC_SOURCE_V18_2026_09_27.md',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'paper/FLAT_TERMINAL_REFERENCE_SOURCE_V18_2026_09_27.md',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/joint_row_minorant_v15_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        source_correlation_adapter_implemented=True,actual_source_symbolic_association_verified=True,
        full200_node_count=full['node_count'],physical_inputs=18,formal_data_inputs=400,
        exact_affine_corners=16,closed_sectors=2,original_sample_count=200,
        lower_gain_per_distance=str(cut.LOWER_GAIN),upper_gain_per_distance=str(cut.UPPER_GAIN),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        numerical_source_certificate_executed=False,actual_optical_exclusion_proved=False,
        full18_recovery_proved=False,full_native_prior_coverage_proved=False)
    target=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_harmonic_source_v18.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({n:report[n] for n in ('status','check_count','full200_node_count','physical_inputs','formal_data_inputs')}))


if __name__=='__main__':main()
