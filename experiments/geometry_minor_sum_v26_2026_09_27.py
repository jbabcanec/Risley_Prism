"""Generic exact controls and symbolic original-source construction only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import geometry_minor_sum_v26_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def circle_family(hidden=False,pole=False):
    """Unrelated six-row rational matrices, never optical coefficient values."""
    b=arithmetic.ExpressionBuilder();t=b.input('t');zero=b.constant(0);one=b.constant(1)
    reciprocal=(one+t.square()).reciprocal()
    x=(one-t.square())*reciprocal;y=2*t*reciprocal
    if hidden:x,y=t*x,t*y
    A=((zero,zero,one,zero),(x,zero,one,zero),(zero,one,one,zero),
       (zero,zero,zero,one),(y,zero,zero,one),(zero,one,zero,one))
    keys=((0,0),(1,0),(2,0),(0,1),(1,1),(2,1));outputs={};rows=[]
    for i,row in enumerate(A):
        names=tuple('coefficient:'+str(i)+':'+str(j) for j in range(4))
        rows.append(names);outputs.update(zip(names,row))
    if pole:outputs['original_unused_pole']=t.reciprocal()
    return b.freeze(outputs),tuple(rows),keys


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    source,rows,keys=circle_family();box={'t':(-1,1)}
    pairs=gate.four_axis_pairs((0,1),(0,2))
    options=dict(sample_count=200,edge_pairs=pairs,mass_lower=(F(3,2),)*2,
                 mass_upper=(F(3,2),)*2,determinant_lower=F(1,64),trace_upper=7)
    proof=gate.enclose_generic_minor_sum(source,box,rows,keys,**options)
    check('four-axis weighted sum gives positive whole-region floor',proof['status']=='ready' and proof['rank_proved'])
    context=proof['compiled']['context']
    check('all four distinct unordered pair terms retained',len(context['edge_pairs'])==4 and len(set(context['edge_pairs']))==4)
    check('degree-four minors and degree-eight sum recorded',context['coefficient_minor_degree']==4 and context['weighted_sum_coefficient_degree']==8)
    check('all six mass sum and trace guards checked together',len(proof['guard_intervals'])==6 and proof['whole_cell_guards_checked'])
    check('exact equal-weight coefficients including same-axis masses',context['pair_coefficients']==(F(1,16),)*4)
    check('positive determinant trace floor is exact rational',proof['gram_floor']==27*F(1,64)/7**3)
    check('fresh generic replay accepts exact context',gate.verify_generic_enclosure(source,box,proof,rows,keys,**options))
    check('generic gate never asserts optical source or instance',not proof['source_binding_verified'] and not proof['actual_optical_rank_proved'] and not proof['physical_existence_proved'])
    check('selected coefficient rows retain original N200',context['sample_count']==200 and context['row_keys']==keys)
    check('complete prefix survives polynomial collection',proof['collection']['dag'].nodes[:len(proof['compiled']['dag'].nodes)]==proof['compiled']['dag'].nodes)
    fallback=gate.enclose_generic_minor_sum(source,box,rows,keys,max_collection_operations=0,**options)
    check('collection exhaustion falls back to complete grouped DAG',fallback['collection']['status']=='fallback' and fallback['collection']['dag']==fallback['compiled']['dag'])
    check('complete shared collection materially improves floor proof',not fallback['rank_proved'] and proof['rank_proved'])
    t=S.symbols('t',real=True);x=(1-t*t)/(1+t*t);y=2*t/(1+t*t)
    check('generic rational circle identity exact without domain cancellation',S.cancel(x*x+y*y-1)==0)
    check('every fixed selected minor has a zero inside the same region',x.subs(t,-1)==x.subs(t,1)==y.subs(t,0)==0)
    check('one minor also reverses orientation',y.subs(t,-1)<0<y.subs(t,1))
    mat=S.Matrix(((0,0,1,0),(x,0,1,0),(0,1,1,0),(0,0,0,1),(y,0,0,1),(0,1,0,1)))
    gram=mat.T*mat/2
    check('shared selected sum is uniformly one eighth',S.cancel((x*x+y*y)/8-F(1,8))==0)
    check('full generic Gram determinant exceeds selected partial sum',S.cancel(gram.det()-F(1,8)-(4+(x-y)**2)/16)==0)
    probes=0
    for v in (F(-1),F(-3,4),F(-1,3),F(0),F(2,5),F(4,5),F(1)):
        defect=gram.subs(t,S.Rational(v.numerator,v.denominator))-S.Rational(proof['gram_floor'].numerator,proof['gram_floor'].denominator)*S.eye(4)
        for n in range(1,5):
            for ids in combinations(range(4),n):
                assert defect.extract(ids,ids).det()>0
                probes+=1
    check('105 independent dense rational Gram floor comparisons',probes==105)
    # Orientations and order are deliberately absent from the sum's semantics.
    reversed_pairs=tuple(tuple(tuple(reversed(e)) for e in reversed(pair)) for pair in reversed(pairs))
    equivalent=gate.compile_minor_sum_program(source,rows,keys,**dict(options,edge_pairs=reversed_pairs))
    check('edge orientations pair order and pair-list order canonicalize identically',equivalent==proof['compiled'])
    check('equivalent orientations replay without a favorable choice',gate.verify_generic_enclosure(source,box,proof,rows,keys,**dict(options,edge_pairs=reversed_pairs)))
    duplicate=pairs+(tuple(tuple(reversed(e)) for e in reversed(pairs[0])),)
    check('reversed duplicate pair cannot double count determinant',gate.compile_minor_sum_program(source,rows,keys,**dict(options,edge_pairs=duplicate))['status']=='unresolved')
    for label,change in (
        ('empty selection',dict(edge_pairs=())),
        ('same undirected edge twice',dict(edge_pairs=((pairs[0][0],tuple(reversed(pairs[0][0]))),))),
        ('cross-axis single edge',dict(edge_pairs=((((0,0),(0,1)),pairs[0][1]),))),
        ('boolean original endpoint',dict(edge_pairs=((((False,0),(1,0)),pairs[0][1]),))),
        ('boolean determinant proposal',dict(determinant_lower=True)),
        ('zero determinant proposal',dict(determinant_lower=0)),
        ('zero source column scale',dict(column_scales=(1,1,0,1))),
        ('zero axis weight',dict(axis_weights=(1,0))),
        ('reversed source bounds',dict(mass_lower=(2,2))),
        ('insufficient source node cap',dict(max_nodes=1))):
        check('invalid full-rank proposal refuses '+label,gate.compile_minor_sum_program(source,rows,keys,**dict(options,**change))['status']=='unresolved')
    for label,change in (
        ('sum floor',dict(determinant_lower=2)),
        ('trace',dict(trace_upper=1)),
        ('mass lower',dict(mass_lower=(2,2),mass_upper=(3,3))),
        ('mass upper',dict(mass_lower=(F(1,2),)*2,mass_upper=(1,1)))):
        failed=gate.enclose_generic_minor_sum(source,box,rows,keys,**dict(options,**change))
        check('failed guard retains candidate '+label,failed['status']=='ready' and not failed['rank_proved'] and failed['gram_floor']==0)
    forged=deepcopy(proof);forged['rank_proved']=1
    check('Boolean integer proof alias refused',not gate.verify_generic_enclosure(source,box,forged,rows,keys,**options))
    forged=deepcopy(proof);forged['compiled']['context']['pair_coefficients']=(F(1),)*4;forged['compiled']['fingerprint']=gate._digest(forged['compiled']['context'])
    check('self-hashed enlarged weights refused',not gate.verify_generic_enclosure(source,box,forged,rows,keys,**options))
    check('caller row-count drift refused',not gate.verify_generic_enclosure(source,box,proof,rows,keys,**dict(options,sample_count=3)))
    check('caller weight drift refused',not gate.verify_generic_enclosure(source,box,proof,rows,keys,**dict(options,axis_weights=(F(1,3),F(2,3)))))
    hidden,hr,hk=circle_family(hidden=True)
    hp=gate.enclose_generic_minor_sum(hidden,box,hr,hk,**options)
    check('interior simultaneous all-minor loss is retained',hp['status']=='ready' and not hp['rank_proved'])
    endpoints=[gate.enclose_generic_minor_sum(hidden,{'t':(v,v)},hr,hk,**options) for v in (-1,1)]
    check('hidden-loss family passes only the endpoint controls',all(p['rank_proved'] for p in endpoints))
    pole,pr,pk=circle_family(pole=True)
    check('unused source pole retained before cancellation',gate.enclose_generic_minor_sum(pole,box,pr,pk,**options)['status']=='unresolved')
    signed=[gate.enclose_generic_minor_sum(pole,{'t':interval},pr,pk,**options) for interval in ((F(-1),F(-1,2)),(F(1,2),F(1)))]
    check('positive and negative nonzero original denominator domains survive',all(p['rank_proved'] for p in signed))
    scaledopts=dict(options,column_scales=(2,3,4,5),mass_lower=(24,F(75,2)),mass_upper=(24,F(75,2)),determinant_lower=225,trace_upper=90)
    scaled=gate.enclose_generic_minor_sum(source,box,rows,keys,**scaledopts)
    check('column scales retained in all coefficients masses and trace',scaled['status']=='ready' and scaled['rank_proved'] and scaled['compiled']['context']['column_scales']==(2,3,4,5))
    coeffs=dict(zip(scaled['compiled']['context']['pair_axes'],scaled['compiled']['context']['pair_coefficients']))
    check('unequal same-axis masses use correct opposite-over-selected ratios',coeffs[(0,0)]==F(25,256) and coeffs[(1,1)]==F(1,25) and coeffs[(0,1)]==F(1,16))
    for bad in (((0,1),(1,0)),((False,1),(0,2)),((0,0),(0,1))):
        try:gate.four_axis_pairs(*bad);refused=False
        except (TypeError,ValueError):refused=True
        check('four-axis helper invalid sample pair refusal '+str(bad),refused)

    forbidden=AssertionError('Numerical optical and rotor evaluation is forbidden')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_generic_minor_sum',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4);fp=gate._fingerprint(graph)
        actual=gate.compile_optical_minor_sum(graph,edge_pairs=pairs)
        check('actual source compiles four-axis sum symbolically',actual['status']=='ready')
        check('fresh complete symbolic source replay passes',gate.verify_optical_minor_sum(graph,actual,edge_pairs=pairs))
        d=actual['declaration'];pg=actual['program'];src=actual['source']
        check('all18 and original native affine box retained',len(d['input_names'])==14 and d['affine_bounds']==extension.NATIVE_AFFINE_BOX and d['all18_parameters_retained'])
        check('four phase-varying axis choices compile without observations',len(pg['context']['edge_pairs'])==4 and pg['dag'].input_names==src['dag'].input_names)
        check('compiled source identity is not an optical rank or return proof',d['source_binding_verified'] and not d['rank_proved'] and not d['actual_return_premises_verified'] and not actual['actual_optical_rank_proved'])
        check('all original source operations are exact prefix',pg['dag'].nodes[:len(src['dag'].nodes)]==src['dag'].nodes)
        check('clock and original output indices remain authenticated',d['rational_sample_step']==graph.dt and all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        selected=((2,1),(0,0),(1,0),(0,1),(2,0),(1,1))
        sparse=gate.compile_optical_minor_sum(graph,edge_pairs=pairs,row_keys=selected)
        check('six selected rows preserve original order and sample count',sparse['status']=='ready' and sparse['declaration']['row_keys']==selected and sparse['declaration']['sample_count']==4)
        check('sparse source cannot replay as default full rows',not gate.verify_optical_minor_sum(graph,sparse,edge_pairs=pairs))
        data=gate.compile_optical_minor_sum(graph,edge_pairs=pairs,data_radius=50)
        check('data-conditioned agreement remains an unverified bound premise',data['status']=='ready' and not data['declaration']['data_cap_verified'])
        check('different data-cap source cannot replay as universal',not gate.verify_optical_minor_sum(graph,data,edge_pairs=pairs))
        narrow=deepcopy(graph);narrow.rational_bounds[9]=(F(7,5),F(8,5));narrow.rational_bounds[12]=(60,70)
        narrow.inequalities.append(Constraint('v26:retained-extra',Polynomial.variable(16),'ge'))
        nc=gate.compile_optical_minor_sum(narrow,edge_pairs=pairs)
        check('restricted hardware affine cell and extra source guards remain bound',nc['status']=='ready' and nc['declaration']['input_bounds'][9]==(F(7,5),F(8,5)) and nc['declaration']['source_affine_bounds'][0]==(60,70) and not gate.verify_optical_minor_sum(graph,nc,edge_pairs=pairs))
        bad=deepcopy(actual);bad['declaration']['rank_proved']=True;bad['fingerprint']=gate._digest(bad['declaration'])
        check('self-hashed physical rank overclaim rejected',not gate.verify_optical_minor_sum(graph,bad,edge_pairs=pairs))
        bad=deepcopy(actual);bad['declaration']['all18_parameters_retained']=1
        check('source Boolean integer alias rejected',not gate.verify_optical_minor_sum(graph,bad,edge_pairs=pairs))
        changed=deepcopy(graph);changed.equalities.pop()
        check('missing physical source equation is refused',gate.compile_optical_minor_sum(changed,edge_pairs=pairs)['status']=='unresolved')
        changed=deepcopy(graph);changed.output_indices[0]=(changed.output_indices[0][1],changed.output_indices[0][0])
        check('altered original output mapping refused',gate.compile_optical_minor_sum(changed,edge_pairs=pairs)['status']=='unresolved')
        check('unselected edge endpoints refused',gate.compile_optical_minor_sum(graph,edge_pairs=pairs,row_keys=((0,0),(1,0)))['status']=='unresolved')
        check('symbolic node cap refuses without partial certificate',gate.compile_optical_minor_sum(graph,edge_pairs=pairs,max_nodes=1)['status']=='unresolved')
        moving=deepcopy(graph);original=gate.compile_minor_sum_program
        def mutate(*args,**kwargs):
            result=original(*args,**kwargs);moving.inequalities.append(Constraint('v26:in-flight',Polynomial.variable(17),'ge'));return result
        with patch.object(gate,'compile_minor_sum_program',side_effect=mutate):
            changed=gate.compile_optical_minor_sum(moving,edge_pairs=pairs)
        check('in-flight physical source mutation cannot inherit authentication',changed['status']=='unresolved')
        full=gate.compile_optical_minor_sum(build_reduced_transfer_graph(200),edge_pairs=pairs)
        check('full200 source symbolically compiles finite four-minor sum',full['status']=='ready')
        check('full200 retains all400 rows and fourteen nonlinear inputs',len(full['declaration']['row_keys'])==400 and len(full['program']['dag'].input_names)==14)
        check('new polynomial appendage adds no divisions',not any(n.op=='reciprocal' for n in full['program']['dag'].nodes[len(full['source']['dag'].nodes):]))
        check('original actual source not mutated',gate._fingerprint(graph)==fp)

    paths=('risley_lattice/geometry_minor_sum_v26_2026_09_27.py','paper/GEOMETRY_MINOR_SUM_V26_2026_09_27.md',
        'experiments/geometry_minor_sum_v26_2026_09_27.py','risley_lattice/selected_geometry_edges_v25_2026_09_27.py',
        'paper/SELECTED_GEOMETRY_EDGES_V25_2026_09_27.md','paper/PHASE_FREE_RETURN_COVERAGE_V25_2026_09_27.md',
        'risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'risley_lattice/rms_curvature_source_v24_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        exact_generic_principal_minor_comparisons=probes,
        all_four_axis_combinations_compiled=True,weighted_finite_minor_sum_implemented=True,
        unordered_undirected_pair_duplicates_refused=True,orientation_independent=True,
        all_six_whole_cell_guards_required=True,cross_axis_mass_cancellation_verified=True,
        same_axis_opposite_mass_ratio_retained=True,original_domain_prefix_retained=True,
        collection_fallback_transactional=True,whole_expression_collection_improves_generic_floor=True,
        no_fixed_minor_generic_family_has_sum_floor=True,hidden_all_minor_rank_loss_retained=True,
        original_separate_axis_RMS_budget_not_duplicated=True,all18_source_preserved=True,
        original_source_symbolic_binding_verified=True,clock_and_row_keys_retained=True,
        actual_return_premises_verified=False,numerical_optical_wrapper_implemented=False,
        coefficient_minor_degree=4,weighted_sum_coefficient_degree=8,whole_cell_guard_count=6,
        full200_source_nodes=len(full['source']['dag'].nodes),full200_program_nodes=len(full['program']['dag'].nodes),
        full200_inputs=14,full200_rows=400,full200_selected_minor_pairs=4,
        actual_optical_rank_proved=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/geometry_minor_sum_v26.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),source_nodes=report['full200_source_nodes'],
        program_nodes=report['full200_program_nodes'],report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
