"""Independent generic harmonic audit; actual source compilation is symbolic."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
from itertools import product
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import terminal_harmonic_source_v18_2026_09_27 as source
from risley_lattice import terminal_harmonic_sharp_v18_2026_09_27 as sharp
from risley_lattice import center_expression_arithmetic_2026_09_27 as a
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import reduced_transfer_graph as reduced
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,condition):
        assert bool(condition),name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    # Independent amplitude chart comparison, on free exact Pythagorean data.
    chart=((F(5,12),F(3,4)),(F(5,13),F(3,5)))
    check('closed positive chart image endpoints exact',source.sine_amplitude_covers_tangent(*chart,1))
    check('negative chart orientation reflected correctly',source.sine_amplitude_covers_tangent((-F(3,4),-F(5,12)),chart[1],-1))
    check('overlarge lower sine endpoint refused',not source.sine_amplitude_covers_tangent(chart[0],(F(5,13)+F(1,1000),F(3,5)),1))
    check('undersized upper sine endpoint refused',not source.sine_amplitude_covers_tangent(chart[0],(F(5,13),F(3,5)-F(1,1000)),1))
    check('crossing interval has no single closed sign sector',all(not source.sine_amplitude_covers_tangent((-F(5,12),F(3,4)),(0,1),sign) for sign in (-1,1)))
    check('both closed intersections retain the crossing interval',source.sine_amplitude_covers_tangent((-F(5,12),0),(0,F(5,13)),-1) and source.sine_amplitude_covers_tangent((0,F(3,4)),(0,F(3,5)),1))
    check('zero branch admitted by both sectors',all(source.sine_amplitude_covers_tangent((0,0),(0,0),sign) for sign in (-1,1)))
    check('zero amplitude cannot receive positive floor',not source.sine_amplitude_covers_tangent((0,0),(F(1,100),1),1))
    check('negative sign does not accept positive tangent interval',not source.sine_amplitude_covers_tangent(chart[0],chart[1],-1))
    check('Boolean sign rejected',refuses(lambda:source.sine_amplitude_covers_tangent((0,0),(0,0),True)))
    check('wrong radical branch blocked in tan15 comparison',not source.tangent_within_fifteen(F(15,4)))
    check('rational interior and exterior tan15 bounds',source.tangent_within_fifteen(F(4,15)) and not source.tangent_within_fifteen(F(27,100)))
    t,u=sp.symbols('t u',nonnegative=True)
    check('squared sine chart monotonicity identity',sp.cancel(u*u/(1+u*u)-t*t/(1+t*t)-(u-t)*(u+t)/((1+u*u)*(1+t*t)))==0)
    # The margin helper is only scalar exact arithmetic; these are not source targets.
    distance=14*(F(17501,25984)+F(11,3))
    check('original RMS squared equality admitted',source.margin_gate(F(-5,3),F(1,2),16,distance))
    check('increasing original N breaks tight gate',not source.margin_gate(F(-5,3),F(1,2),17,distance))
    check('negative slack not rescued by squaring',not source.margin_gate(4,0,1,distance))
    check('zero RMS still enforces coordinate cap',not source.margin_gate(F(11,3)+F(1,100),0,200,distance))
    check('malformed RMS refused',refuses(lambda:source.margin_gate(1,F(-1,10),200,distance)))
    # Distinct generic upper-gap fixture with every affine coordinate active.
    b=a.ExpressionBuilder();q=b.input('q');d=b.input('d');g=b.input('g');px=b.input('px');py=b.input('py')
    radical=(1+q.square()).sqrt()
    cancel=(d+g+px+py)*radical-d*radical-g*radical-px*radical-py*radical
    C=F(12,5)*d+2+q.square()+(g+1)/4+(px+2)/8+(2-py)/16+cancel
    dag=b.freeze({'C':C});box={'q':(F(-1,2),F(1,2)),'d':(2,3),'g':(-1,1),'px':(-2,1),'py':(-1,2)}
    args=dict(correlation_output='C',affine_names=('d','g','px','py'),distance_name='d',
        amplitude_interval=(F(1,10),F(1,5)),sector=1,selected_samples=(3,9),original_sample_count=200,
        axis_rms=(F(3,100),F(1,25)))
    cert=sharp.certify_terminal_harmonic(dag,box,**args)
    check('distinct upper-gap whole-cell exclusion',cert['relaxation_excluded'])
    check('exact upper-gap minimum retained',cert['gap_lower_bounds'][sharp.UPPER_GAP]==2)
    check('two-axis original noise radius',cert['context']['noise_squared']==1)
    check('all completed variants contain sixteen corners',all(len(v['corner_lower_bounds'])==16 for v in cert['variant_certificates'] if v['status']=='ready'))
    probes=0
    for qq,dd,gg,xx,yy in product((F(-1,2),F(-1,7),F(0),F(2,9),F(1,2)),(F(2),F(5,2),F(3)),(F(-1),F(0),F(1)),(F(-2),F(1,3),F(1)),(F(-1),F(1,4),F(2))):
        gap=2+qq*qq+(gg+1)/4+(xx+2)/8+(2-yy)/16
        assert gap>=cert['gap_lower_bounds'][sharp.UPPER_GAP];probes+=1
    check('independent full-product upper-gap comparisons',probes==405)
    boundary=sharp.certify_terminal_harmonic(dag,box,**dict(args,axis_rms=(F(3,50),F(2,25))))
    check('exact two-axis noise equality survives',boundary['context']['noise_squared']==4 and not boundary['relaxation_excluded'])
    check('unpolarized input sign bound on replay',not sharp.verify_terminal_harmonic(dag,box,cert,**dict(args,sector=-1)))
    check('whole-cell certificate fresh replay',sharp.verify_terminal_harmonic(dag,box,cert,**args))
    check('budget cannot authorize partial corners',sharp.certify_terminal_harmonic(dag,box,**args,max_corner_variants=0)['status']=='unresolved')
    check('nonaffine hardware correlation rejected',not sharp.certify_terminal_harmonic(b.freeze({'C':d*g}),box,**args)['relaxation_excluded'])
    zero=b.freeze({'C':b.constant(0)})
    check('zero wedge and zero correlation survive both signs',all(not sharp.certify_terminal_harmonic(zero,box,**dict(args,sector=sign,amplitude_interval=(0,0),axis_rms=(0,0)))['relaxation_excluded'] for sign in (-1,1)))
    db=a.ExpressionBuilder();xx=db.input('q')
    for name in ('d','g','px','py'):db.input(name)
    singular=xx.reciprocal();bad=db.freeze({'C':db.constant(100),'canceled':singular-singular})
    check('original canceled reciprocal domain remains mandatory',sharp.certify_terminal_harmonic(bad,box,**args)['status']=='unresolved')
    for key,value in (('relaxation_excluded',1),('actual_optical_exclusion_proved',True)):
        forged=deepcopy(cert);forged[key]=value
        check('typed generic proof corruption '+key,not sharp.verify_terminal_harmonic(dag,box,forged,**args))
    check('changed amplitude interval rebound',not sharp.verify_terminal_harmonic(dag,box,cert,**dict(args,amplitude_interval=(0,1))))
    check('changed original sample count rebound',not sharp.verify_terminal_harmonic(dag,box,cert,**dict(args,original_sample_count=199)))
    # Original source compilation only. Every numerical optical path is barred.
    def forbidden(*args,**kwargs):raise AssertionError('Actual numerical source use is forbidden in this audit')
    with patch.object(a,'evaluate_dag',forbidden),patch.object(a,'verify_evaluation',forbidden),\
         patch.object(extension,'evaluate_dag',forbidden),patch.object(extension,'enclose_extension_coefficients',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'witness_from_theta',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'evaluate',forbidden),\
         patch.object(reduced.ReducedTransferGraph,'observation_constraints',forbidden),\
         patch.object(Polynomial,'evaluate',forbidden),patch.object(sharp,'certify_terminal_harmonic',forbidden),\
         patch.object(source,'certify_harmonic_source',forbidden):
        graph=reduced.build_reduced_transfer_graph(4);compiled=source.compile_harmonic_source(graph,selected_samples=(3,0))
        check('nonordered selected rows compile symbolically',compiled['status']=='ready')
        decl=compiled['declaration'];dag2=compiled['dag']
        check('caller selected ordering and paired axes bound',decl['row_keys']==((3,0),(3,1),(0,0),(0,1)))
        check('physical eighteen plus four formal target inputs',len(decl['physical_input_names'])==18 and len(dag2.input_names)==22)
        check('original complete clock retained for sparse selection',decl['original_sample_count']==4 and decl['sample_step']==F(1,20))
        check('original candidate domains remain as prefix',dag2.nodes[:len(compiled['reference']['dag'].nodes)]==compiled['reference']['dag'].nodes)
        bindings=decl['row_bindings'];extra=tuple(('audit_unit_'+str(i),r['unit_rotor_node']) for i,r in enumerate(bindings))
        augmented=a.ExpressionDAG(dag2.nodes,dag2.input_names,dag2.outputs+extra)
        ancestry=flat.input_ancestors(augmented,tuple(name for name,index in extra))
        check('terminal unit weights contain only actual h3 and p3',all(set(ancestry[name])==({'h3','p3'} if bindings[i]['row_key'][0] else {'p3'}) for i,(name,index) in enumerate(extra)))
        cref=flat.input_ancestors(dag2,tuple(r['reference_output'] for r in bindings))
        check('all reference ancestors exclude terminal amplitude and rotor',all(not set(names)&{'h3','p3','a3'} for names in cref.values()))
        corr=flat.input_ancestors(dag2,(source.CORRELATION,))[source.CORRELATION]
        check('formal targets occur exactly in the unpolarized correlation',all(r['target_input'] in corr for r in bindings) and decl['correlation_is_unpolarized'] is True)
        check('amplitude coordinate is retained separately from correlation', 'a3' in dag2.input_names and 'a3' not in corr)
        check('all four affine coordinates remain in correlation',set(source.AFFINE)<=set(corr))
        check('no full prior or actual recovery assertion',decl['full_prior_coverage_proved'] is False and decl['outside_fifteen_degree_intersection_unresolved'] is True)
        check('fresh sparse original source replay',source.verify_harmonic_source(graph,compiled,selected_samples=(3,0)))
        check('different selected order is rejected',not source.verify_harmonic_source(graph,compiled,selected_samples=(0,3)))
        changed=deepcopy(compiled);changed['declaration']['row_bindings'][0]['unit_rotor_node']=changed['declaration']['row_bindings'][1]['unit_rotor_node']
        check('axis weight node corruption rejected',not source.verify_harmonic_source(graph,changed,selected_samples=(3,0)))
        changed=deepcopy(compiled);changed['declaration']['correlation_is_unpolarized']=1
        check('source Boolean alias corruption rejected',not source.verify_harmonic_source(graph,changed,selected_samples=(3,0)))
        changed_graph=deepcopy(graph);changed_graph.dt=F(1,21)
        check('foreign physical clock rejected',source.compile_harmonic_source(changed_graph)['status']=='unresolved')
        check('source cap emits no partial optical program',source.compile_harmonic_source(graph,max_nodes=0)['dag'] is None)
    paths=(
        'risley_lattice/terminal_harmonic_source_v18_2026_09_27.py','risley_lattice/terminal_harmonic_sharp_v18_2026_09_27.py',
        'paper/TERMINAL_HARMONIC_SOURCE_V18_2026_09_27.md','experiments/terminal_harmonic_source_v18_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/terminal_harmonic_source_v18.json',
        'paper/TERMINAL_HARMONIC_SOURCE_INDEPENDENT_AUDIT_V18_2026_09_27.md',
        'experiments/terminal_harmonic_source_independent_audit_v18_2026_09_27.py',
        'risley_lattice/flat_terminal_reference_source_v18_2026_09_27.py',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py','risley_lattice/joint_row_minorant_v15_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_exact_product_comparisons=probes,symbolic_source_samples=4,symbolic_selected_samples=[3,0],
        all16_affine_corners_checked=True,closed_sector_zero_preserved=True,tangent_sine_chart_distinguished=True,
        numerical_optical_API_review='static_only',numerical_optical_API_executed=False,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,rotor_expression_evaluations=0,observations_instantiated=0)
    output=ROOT/'experiments/results/universal_attack_2026_09_27/terminal_harmonic_source_independent_audit_v18.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({name:report[name] for name in ('status','check_count','independent_exact_product_comparisons')}))


if __name__=='__main__':main()
