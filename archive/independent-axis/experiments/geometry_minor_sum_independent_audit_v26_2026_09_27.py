"""Independent exact algebra and source-only checks; no optical numerics."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import geometry_minor_sum_v26_2026_09_27 as engine
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph

CHECKS=[]
def check(name,condition):
    if not condition:raise AssertionError(name)
    CHECKS.append(name)


def emit(rows,builder=None,extra=None):
    b=builder or ar.ExpressionBuilder();out=dict(extra or {});names=[]
    for i,row in enumerate(rows):
        ns=tuple('audit:'+str(i)+':'+str(j) for j in range(4));names.append(ns)
        for n,x in zip(ns,row):out[n]=x if isinstance(x,ar.Expr) else b.constant(x)
    return b.freeze(out),tuple(names)


def exact_gram(rows,keys,weights,scales):
    A=S.Matrix([[S.Rational(x)*S.Rational(s) for x,s in zip(row,scales)] for row in rows])
    W=S.diag(*[S.Rational(weights[a]) for _,a in keys]);G=A.T*W*A
    masses=tuple(F(sum(W[i,i]*A[i,2+a]**2 for i,k in enumerate(keys) if k[1]==a)) for a in range(2))
    edges=[];vectors={}
    for a in range(2):
        for i,j in combinations([i for i,k in enumerate(keys) if k[1]==a],2):
            e=tuple(sorted((keys[i],keys[j])));edges.append(e)
            vectors[e]=S.Matrix([[A[i,2+a]*A[j,c]-A[j,2+a]*A[i,c] for c in range(2)]])
    minors={tuple(sorted((e,f))):F(vectors[e].col_join(vectors[f]).det()) for e,f in combinations(edges,2)}
    return G,masses,minors


def main():
    rows=((2,-1,2,0),(-1,3,1,0),(4,2,3,0),(1,1,0,2),(-2,4,0,3),(3,-1,0,1),(2,5,0,4))
    keys=((4,0),(0,0),(2,0),(3,1),(1,1),(0,1),(4,1))
    principal_count=0;determinant_terms=0
    for label,weights,scales in (
        ('unscaled',(F(3,8),F(5,8)),(F(1),)*4),
        ('unequal_scaled',(F(1,4),F(3,4)),(F(2),F(1,2),F(3,2),F(5,4)))):
        G,masses,minors=exact_gram(rows,keys,weights,scales)
        full=F(0)
        for pair,minor in minors.items():
            a,b=(e[0][1] for e in pair)
            coeff=weights[0]**2*weights[1]**2 if a!=b else masses[1-a]*weights[a]**4/masses[a]
            full+=coeff*minor**2;determinant_terms+=1
        check(label+' independent all-edge Cauchy Binet determinant identity',full==F(G.det()) and full>0)
        # Retain every third term; omitted positive terms cannot invalidate a lower bound.
        pairs=tuple(sorted(minors))[::3];lower=tuple(x/2 for x in masses);upper=tuple(2*x for x in masses)
        total=sum((weights[0]**2*weights[1]**2 if e[0][1]!=f[0][1] else lower[1-e[0][1]]*weights[e[0][1]]**4/upper[e[0][1]])*minors[(e,f)]**2 for e,f in pairs)
        source,names=emit(rows)
        settings=dict(sample_count=11,edge_pairs=pairs,axis_weights=weights,column_scales=scales,
            mass_lower=lower,mass_upper=upper,determinant_lower=total/2,trace_upper=2*F(S.trace(G)))
        proof=engine.enclose_generic_minor_sum(source,{},names,keys,**settings)
        check(label+' sparse selected sum passes all six guards',proof['status']=='ready' and proof['rank_proved'] and len(proof['guard_intervals'])==6)
        check(label+' selected lower sum preserves same-axis mass ratios',sum(c*minors[p]**2 for c,p in zip(proof['compiled']['context']['pair_coefficients'],proof['compiled']['context']['edge_pairs']))==total<=full)
        check(label+' exact trace-floor normalization',proof['gram_floor']==27*settings['determinant_lower']/settings['trace_upper']**3)
        for size in range(1,5):
            for indices in combinations(range(4),size):
                assert (G-S.Rational(proof['gram_floor'])*S.eye(4)).extract(indices,indices).det()>=0
                principal_count+=1
        check(label+' all independent Gram-floor principal minors nonnegative',True)
        check(label+' fresh generic proof replay',engine.verify_generic_enclosure(source,{},proof,names,keys,**settings))
        aliases=tuple((tuple(reversed(f)),tuple(reversed(e))) for e,f in reversed(pairs))
        alias=engine.compile_minor_sum_program(source,names,keys,**dict(settings,edge_pairs=aliases))
        check(label+' orientation and pair order canonicalization identical',alias==proof['compiled'])
        duplicate=tuple(pairs)+(aliases[-1],)
        check(label+' reversed duplicate term rejected before double counting',engine.compile_minor_sum_program(source,names,keys,**dict(settings,edge_pairs=duplicate))['status']=='unresolved')
        for what,kw in (
            ('sum',dict(determinant_lower=2*full)),('trace',dict(trace_upper=F(S.trace(G))/2)),
            ('mass lower',dict(mass_lower=(2*masses[0],lower[1]),mass_upper=(3*masses[0],upper[1]))),
            ('mass upper',dict(mass_lower=(masses[0]/4,lower[1]),mass_upper=(masses[0]/2,upper[1])))):
            bad=engine.enclose_generic_minor_sum(source,{},names,keys,**dict(settings,**kw))
            check(label+' false '+what+' proposal cannot claim rank',bad['status']=='ready' and not bad['rank_proved'])
    check('independent dense comparison inventory',principal_count==30 and determinant_terms==72)

    b=ar.ExpressionBuilder();q=b.input('q');w=b.input('w');k=(1+w.square()).sqrt()
    keys=tuple((i,a) for a in range(2) for i in range(3))
    rows=((0,0,k,0),((q+1)*k,0,k,0),(0,k,k,0),(0,0,0,k),((q-1)*k,0,0,k),(0,k,0,k))
    source,names=emit(rows,b);pairs=engine.four_axis_pairs((0,1),(0,2))
    settings=dict(sample_count=13,edge_pairs=pairs,mass_lower=(1,1),mass_upper=(2,2),determinant_lower=F(1,8),trace_upper=12)
    box={'q':(F(-1),F(1)),'w':(F(-1,2),F(1,2))}
    proof=engine.enclose_generic_minor_sum(source,box,names,keys,**settings)
    check('distinct correlated polynomial radical family proves whole-cell rank',proof['status']=='ready' and proof['rank_proved'])
    check('whole weighted sum collected before enclosure',proof['collection']['status']=='ready' and len(proof['collection']['outputs'])==6)
    z,h=S.symbols('z h',real=True)
    symbolic=((0,0,h,0),((z+1)*h,0,h,0),(0,h,h,0),(0,0,0,h),((z-1)*h,0,0,h),(0,h,0,h))
    lookup=dict(zip(keys,symbolic));expressions=[]
    for pair in pairs:
        vectors=[]
        for e in pair:
            i,j=map(lookup.__getitem__,e);a=e[0][1]
            vectors.append([i[2+a]*j[c]-j[2+a]*i[c] for c in range(2)])
        expressions.append(S.Matrix(vectors).det())
    check('each fixed minor has its own exact zero endpoint',all(e.subs(z,1)==0 or e.subs(z,-1)==0 for e in expressions))
    weighted=sum((F(1,32) if p[0][0][1]==p[1][0][1] else F(1,16))*e**2 for p,e in zip(pairs,expressions))
    check('independent complete collection equals three-sixteenths k8 times q2plus1',S.expand(weighted-F(3,16)*h**8*(z*z+1))==0)
    fallback=engine.enclose_generic_minor_sum(source,box,names,keys,max_collection_operations=0,**settings)
    check('uncorrelated grouped fallback safely fails despite true positive sum',fallback['status']=='ready' and fallback['collection']['status']=='fallback' and not fallback['rank_proved'])
    check('all original nodes remain exact prefixes',proof['compiled']['dag'].nodes[:len(source.nodes)]==source.nodes and proof['collection']['dag'].nodes[:len(source.nodes)]==source.nodes)
    check('generic evidence carries no optical rank or source proof',not proof['source_binding_verified'] and not proof['actual_optical_rank_proved'] and not proof['physical_existence_proved'])
    hidden=list(rows);hidden[1]=(q*(q+1)*k,0,k,0);hidden[4]=(q*(q-1)*k,0,0,k)
    hs,hn=emit(hidden,b);hp=engine.enclose_generic_minor_sum(hs,box,hn,keys,**settings)
    check('hidden interior simultaneous minor zero is retained',hp['status']=='ready' and not hp['rank_proved'])
    check('zero operation budget is unresolved without rank',engine.enclose_generic_minor_sum(source,box,names,keys,max_operations=0,**settings)['status']=='unresolved')
    check('node budget cannot return a partial compiled proof',engine.compile_minor_sum_program(source,names,keys,max_nodes=len(source.nodes),**settings)['status']=='unresolved')
    forged=deepcopy(proof);forged['whole_cell_guards_checked']=1
    check('typed Boolean proof alias rejected',not engine.verify_generic_enclosure(source,box,forged,names,keys,**settings))
    forged=deepcopy(proof);forged['gram_floor']*=2
    check('forged final floor rejected',not engine.verify_generic_enclosure(source,box,forged,names,keys,**settings))
    check('changed actual box rejects old certificate',not engine.verify_generic_enclosure(source,dict(box,q=(F(-2),F(2))),proof,names,keys,**settings))
    check('changed original sample count rejects old certificate',not engine.verify_generic_enclosure(source,box,proof,names,keys,**dict(settings,sample_count=12)))
    for label,kw in (
        ('zero axis',dict(axis_weights=(1,0))),('zero scale',dict(column_scales=(1,1,0,1))),
        ('zero sum',dict(determinant_lower=0)),('zero mass',dict(mass_lower=(0,1))),
        ('empty pairs',dict(edge_pairs=())),('cross-axis edge',dict(edge_pairs=((((0,0),(0,1)),((0,0),(1,0))),)))):
        check(label+' refusal preserves unresolved branches',engine.compile_minor_sum_program(source,names,keys,**dict(settings,**kw))['status']=='unresolved')
    poison=ar.ExpressionBuilder();p=poison.input('p');bad=(p-p-1).sqrt()
    ps,pn=emit(((0,0,1,0),(1,0,1,0),(0,1,1,0),(0,0,0,1),(1,0,0,1),(0,1,0,1)),poison,{'unused':bad})
    check('unused original invalid root survives collection and blocks rank',engine.enclose_generic_minor_sum(ps,{'p':0},pn,keys,**settings)['status']=='unresolved')

    forbidden=AssertionError('Optical numerical execution prohibited')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden):
        graph=build_reduced_transfer_graph(5)
        selected=((4,1),(0,0),(3,1),(1,0),(4,0),(0,1),(3,0),(1,1))
        optsettings=dict(row_keys=selected,edge_pairs=engine.four_axis_pairs((0,4),(1,3)),axis_weights=(F(2,5),F(3,5)),
            column_scales=(2,F(1,2),F(3,2),1),mass_lower=(F(1,32),F(1,16)),mass_upper=(700,800),determinant_lower=F(1,3000),trace_upper=12000)
        compiled=engine.compile_optical_minor_sum(graph,**optsettings)
        check('different sparse five-sample actual source compiles symbolically',compiled['status']=='ready')
        d=compiled['declaration'];src=compiled['source'];program=compiled['program']
        check('fresh actual source replay binds four canonical minor pairs',engine.verify_optical_minor_sum(graph,compiled,**optsettings) and len(d['proposal']['edge_pairs'])==4)
        check('all fourteen nonlinear and four native affine coordinates retained',len(d['nonlinear_indices'])==14 and len(d['affine_indices'])==4 and d['all18_parameters_retained'] and d['full_native_affine_box_retained'])
        check('source original clock sparse order and sample count retained',d['sample_count']==5 and d['rational_sample_step']==F(1,20) and d['row_keys']==selected)
        check('actual original prefix and nonlinear inputs retained',program['dag'].nodes[:len(src['dag'].nodes)]==src['dag'].nodes and program['dag'].input_names==src['dag'].input_names and len(src['dag'].input_names)==14)
        check('new actual sum nodes are polynomial and contain no division',all(n.op in ('constant','add','neg','mul','square') for n in program['dag'].nodes[len(src['dag'].nodes):]))
        check('symbolic authentication does not certify returns rank or agreement',d['source_binding_verified'] and not d['actual_return_premises_verified'] and not d['data_cap_verified'] and not compiled['actual_optical_rank_proved'] and not compiled['rank_proved'])
        changed=deepcopy(graph);changed.rational_bounds[17]=(F(-3),F(2))
        check('changed actual native restriction rejects stale program',not engine.verify_optical_minor_sum(changed,compiled,**optsettings))
        bad=deepcopy(compiled);bad['declaration']['all18_parameters_retained']=1
        check('typed actual scope alias rejected',not engine.verify_optical_minor_sum(graph,bad,**optsettings))
        check('changed source row ownership rejects stale program',not engine.verify_optical_minor_sum(graph,compiled,**dict(optsettings,row_keys=tuple(reversed(selected)))))
        check('changed selected pair rejects stale program',not engine.verify_optical_minor_sum(graph,compiled,**dict(optsettings,edge_pairs=engine.four_axis_pairs((0,3),(1,4)))))
        conditioned=engine.compile_optical_minor_sum(graph,data_radius=F(20),**optsettings)
        check('data-conditioned source retains unproved margin obligations',conditioned['status']=='ready' and not conditioned['declaration']['data_cap_verified'] and conditioned['declaration']['required_normalized_root_margins'][1]>0)
        check('actual cap unresolved without numerical fallback',engine.compile_optical_minor_sum(graph,max_nodes=0,**optsettings)['status']=='unresolved')

    paths=(
        'paper/GEOMETRY_MINOR_SUM_INDEPENDENT_AUDIT_V26_2026_09_27.md',
        'experiments/geometry_minor_sum_independent_audit_v26_2026_09_27.py',
        'paper/GEOMETRY_MINOR_SUM_V26_2026_09_27.md',
        'risley_lattice/geometry_minor_sum_v26_2026_09_27.py',
        'experiments/geometry_minor_sum_v26_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/geometry_minor_sum_v26.json',
        'risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'risley_lattice/rms_curvature_source_v24_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    author=json.loads((ROOT/paths[5]).read_text())
    check('final author report and current source bindings replayed',author['status']=='PASS' and author['check_count']==71 and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['source_sha256'].items()))
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        independent_full_determinant_terms=determinant_terms,independent_principal_minor_comparisons=principal_count,
        finite_sum_shared_dependencies_verified=True,canonical_duplicate_refusal_verified=True,
        all_six_whole_cell_guards_required=True,source_mass_ratios_verified=True,
        phase_uniform_carrier_does_not_verify_optical_return_premises=True,
        original_domains_preserved=True,remaining_defects_found=0,
        actual_source_symbolic_binding_verified=True,actual_source_symbolic_samples=5,
        source_binding_verified=False,actual_optical_rank_proved=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/geometry_minor_sum_independent_audit_v26.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
