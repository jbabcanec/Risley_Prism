"""Independent exact generic and source-symbolic audit; no optical numerics."""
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
from risley_lattice import selected_geometry_edges_v25_2026_09_27 as edge
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph

CHECKS=[]
def check(name,condition):
    if not condition:raise AssertionError(name)
    CHECKS.append(name)


def emit(rows,keys,builder=None,extra=None):
    b=builder or ar.ExpressionBuilder();out=dict(extra or {});names=[]
    for i,row in enumerate(rows):
        ns=tuple('independent:'+str(i)+':'+str(j) for j in range(4));names.append(ns)
        for name,value in zip(ns,row):out[name]=value if isinstance(value,ar.Expr) else b.constant(value)
    return b.freeze(out),tuple(names)


def independent(rows,keys,weights,scales,edges):
    A=S.Matrix([[S.Rational(v)*S.Rational(s) for v,s in zip(row,scales)] for row in rows])
    W=S.diag(*[S.Rational(weights[k[1]]) for k in keys]);G=A.T*W*A
    masses=tuple(sum(W[i,i]*A[i,2+a]**2 for i,k in enumerate(keys) if k[1]==a) for a in range(2))
    lookup=dict(zip(keys,range(len(keys))));vectors=[]
    for pair in edges:
        i,j=map(lookup.__getitem__,pair);a=pair[0][1]
        vectors.append([A[i,2+a]*A[j,k]-A[j,2+a]*A[i,k] for k in range(2)])
    minor=S.Matrix(vectors).det()
    return G,tuple(F(x) for x in masses),F(minor),F(S.trace(G))


def main():
    weights=(F(2,5),F(3,5));scales=(F(2),F(1,2),F(3,2),F(5,4))
    cross_rows=((2,1,3,0),(-1,4,2,0),(3,-2,0,4),(1,5,0,1))
    cross_keys=((2,0),(0,0),(3,1),(1,1));cross_edges=((cross_keys[0],cross_keys[1]),(cross_keys[2],cross_keys[3]))
    same_rows=((0,0,1,0),(2,1,3,0),(-1,3,2,0),(1,-1,0,4))
    same_keys=((2,0),(0,0),(3,0),(1,1));same_edges=((same_keys[0],same_keys[1]),(same_keys[0],same_keys[2]))
    principal_count=0
    for label,rows,keys,edges in (('cross',cross_rows,cross_keys,cross_edges),('same',same_rows,same_keys,same_edges)):
        G,masses,minor,trace=independent(rows,keys,weights,scales,edges)
        source,names=emit(rows,keys)
        settings=dict(sample_count=9,edges=edges,axis_weights=weights,column_scales=scales,
            mass_lower=masses,mass_upper=masses,minor_lower=abs(minor),orientation=1 if minor>0 else -1,trace_upper=trace)
        proof=edge.enclose_generic_edges(source,{},names,keys,**settings)
        check(label+' exact dense scaled fixture passes all six boundary guards',proof['status']=='ready' and proof['rank_proved'] and len(proof['guard_intervals'])==6 and all(v==(F(0),F(0)) for v in proof['guard_intervals'].values()))
        delta=(weights[0]**2*weights[1]**2*minor**2 if label=='cross' else masses[1]/masses[0]*weights[0]**4*minor**2)
        check(label+' independently reconstructed determinant lower',F(G.det())>=delta and proof['compiled']['context']['determinant_lower']==delta)
        if label=='cross':check('cross axis masses cancel exactly in four-row determinant',F(G.det())==delta)
        check(label+' independently reconstructed trace-to-floor formula',proof['gram_floor']==27*delta/trace**3)
        M=G-S.Rational(proof['gram_floor'])*S.eye(4)
        for n in range(1,5):
            for inds in combinations(range(4),n):
                assert M.extract(inds,inds).det()>=0;principal_count+=1
        check(label+' lower floor is PSD by all exact principal minors',True)
        check(label+' fresh generic replay binds exact source and rows',edge.verify_generic_enclosure(source,{},proof,names,keys,**settings))
        reversed_edges=((edges[0][1],edges[0][0]),edges[1])
        changed=dict(settings,edges=reversed_edges,orientation=-settings['orientation'])
        rev=edge.enclose_generic_edges(source,{},names,keys,**changed)
        check(label+' reversing one edge and orientation preserves valid floor',rev['rank_proved'] and rev['gram_floor']==proof['gram_floor'])
        wrong=edge.enclose_generic_edges(source,{},names,keys,**dict(settings,orientation=-settings['orientation']))
        check(label+' wrong minor orientation prevents rank claim',wrong['status']=='ready' and not wrong['rank_proved'] and wrong['gram_floor']==0)
        for what,changed in (
            ('mass lower',dict(settings,mass_lower=(masses[0]+1,masses[1]),mass_upper=(masses[0]+1,masses[1]))),
            ('mass upper',dict(settings,mass_lower=(masses[0]/2,masses[1]),mass_upper=(masses[0]/2,masses[1]))),
            ('minor',dict(settings,minor_lower=abs(minor)+1)),
            ('trace',dict(settings,trace_upper=trace/2))):
            bad=edge.enclose_generic_edges(source,{},names,keys,**changed)
            check(label+' false '+what+' guard cannot pass',bad['status']=='ready' and not bad['rank_proved'])
        bad=deepcopy(proof);bad['whole_cell_guards_checked']=1
        check(label+' typed Boolean alias rejected',not edge.verify_generic_enclosure(source,{},bad,names,keys,**settings))
        check(label+' original sample-count replay binding retained',not edge.verify_generic_enclosure(source,{},proof,names,keys,**dict(settings,sample_count=8)))
    check('independent complete principal-minor comparison inventory',principal_count==30)

    b=ar.ExpressionBuilder();q=b.input('q');k=(1+q.square()).sqrt()
    keys=((0,0),(1,0),(2,0),(0,1));edges=((keys[0],keys[1]),(keys[0],keys[2]))
    rows=((0,0,k,0),(k,0,k,0),(0,k,k,0),(0,0,0,k))
    source,names=emit(rows,keys,b)
    settings=dict(sample_count=7,edges=edges,axis_weights=weights,
        mass_lower=(1,F(1,2)),mass_upper=(2,1),minor_lower=F(3,4),orientation=1,trace_upper=3)
    box={'q':(F(-1,4),F(1,4))}
    proof=edge.enclose_generic_edges(source,box,names,keys,**settings)
    check('whole-cell shared radical same-axis gate passes',proof['status']=='ready' and proof['rank_proved'])
    check('all six shared-radical guards collected transactionally',proof['collection']['status']=='ready' and len(proof['collection']['outputs'])==6)
    check('whole-cell source prefix retained before exact collection',proof['compiled']['dag'].nodes[:len(source.nodes)]==source.nodes and proof['collection']['dag'].nodes[:len(source.nodes)]==source.nodes)
    check('generic rank proves no optical or source provenance',not proof['source_binding_verified'] and not proof['actual_optical_rank_proved'] and not proof['physical_existence_proved'])
    hidden,names2=emit(((0,0,k,0),(q*k,0,k,0),(0,k,k,0),(0,0,0,k)),keys,b)
    hidden_proof=edge.enclose_generic_edges(hidden,box,names2,keys,**settings)
    check('hidden interior rank-loss survives whole-cell gate',hidden_proof['status']=='ready' and not hidden_proof['rank_proved'])
    fallback=edge.enclose_generic_edges(source,box,names,keys,max_collection_operations=0,**settings)
    check('bounded collection preserves complete grouped fallback',fallback['status']=='ready' and fallback['collection']['status']=='fallback' and fallback['collection']['outputs']==())
    check('operation cap returns unresolved without rank claim',edge.enclose_generic_edges(source,box,names,keys,max_operations=0,**settings)['status']=='unresolved')
    check('node cap returns unresolved without partial program',edge.compile_edge_program(source,names,keys,max_nodes=len(source.nodes),**settings)['status']=='unresolved')
    poison=ar.ExpressionBuilder();z=poison.input('z');badroot=(z-z-1).sqrt()
    badsource,badnames=emit(cross_rows,cross_keys,poison,{'unused_bad_domain':badroot})
    badset=dict(sample_count=9,edges=cross_edges,axis_weights=weights,mass_lower=(F(1,100),F(1,100)),mass_upper=(1000,1000),minor_lower=F(1,100),trace_upper=10000)
    poisonproof=edge.enclose_generic_edges(badsource,{'z':0},badnames,cross_keys,**badset)
    check('unused original invalid root is not canceled by rank polynomial',poisonproof['status']=='unresolved' and not poisonproof['rank_proved'])
    for label,changes in (
        ('zero axis weight',dict(axis_weights=(1,0))),('zero column scale',dict(column_scales=(1,0,1,1))),
        ('boolean orientation',dict(orientation=True)),('zero minor proposal',dict(minor_lower=0)),
        ('zero mass lower',dict(mass_lower=(0,F(1,2)))),
        ('duplicate reversed edge',dict(edges=(edges[0],tuple(reversed(edges[0]))))),
        ('cross-axis single edge',dict(edges=((keys[0],keys[3]),edges[1])))):
        check(label+' rejected without deleting a rank branch',edge.compile_edge_program(source,names,keys,**dict(settings,**changes))['status']=='unresolved')
    altered=deepcopy(proof);altered['compiled']['context']['proposed_gram_floor']*=2
    check('forged proposal floor rejected by fresh reconstruction',not edge.verify_generic_enclosure(source,box,altered,names,keys,**settings))
    check('changed actual input box rejects old enclosure',not edge.verify_generic_enclosure(source,{'q':(F(-1,2),F(1,2))},proof,names,keys,**settings))

    forbidden=AssertionError('Optical numerical execution prohibited')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4)
        selected=((3,1),(0,0),(2,1),(1,0),(3,0))
        optsettings=dict(row_keys=selected,edges=((selected[1],selected[3]),(selected[0],selected[2])),
            axis_weights=weights,column_scales=scales,mass_lower=(F(1,16),F(1,16)),mass_upper=(500,600),
            minor_lower=F(1,300),orientation=-1,trace_upper=10000)
        compiled=edge.compile_optical_edges(graph,**optsettings)
        check('different sparse actual source compiles symbolically',compiled['status']=='ready')
        d=compiled['declaration'];src=compiled['source'];program=compiled['program']
        check('actual source fresh replay binds selected order and oriented edges',edge.verify_optical_edges(graph,compiled,**optsettings))
        check('all fourteen nonlinear and four affine coordinates remain',len(d['nonlinear_indices'])==14 and len(d['affine_indices'])==4 and d['all18_parameters_retained'] and d['full_native_affine_box_retained'])
        check('actual source clock original sample count and sparse keys preserved',d['sample_count']==4 and d['rational_sample_step']==F(1,20) and d['row_keys']==selected)
        check('actual original operation prefix preserved without observations',program['dag'].nodes[:len(src['dag'].nodes)]==src['dag'].nodes and program['dag'].input_names==src['dag'].input_names and len(src['dag'].input_names)==14)
        check('new actual rank guard nodes are polynomial only',all(n.op in ('constant','add','neg','mul','square') for n in program['dag'].nodes[len(src['dag'].nodes):]))
        check('source authentication proves no rank or physical witness',d['source_binding_verified'] and not compiled['rank_proved'] and not compiled['actual_optical_rank_proved'] and not compiled['physical_existence_proved'] and not d['data_cap_verified'])
        changed=deepcopy(graph);changed.rational_bounds[16]=(F(-2),F(4))
        check('native source restriction mutation rejects stale compilation',not edge.verify_optical_edges(changed,compiled,**optsettings))
        bad=deepcopy(compiled);bad['declaration']['all18_parameters_retained']=1
        check('actual typed scope forgery rejected',not edge.verify_optical_edges(graph,bad,**optsettings))
        check('actual changed edge orientation rejects stale compilation',not edge.verify_optical_edges(graph,compiled,**dict(optsettings,orientation=1)))
        check('actual original row reordering rejects stale compilation',not edge.verify_optical_edges(graph,compiled,**dict(optsettings,row_keys=tuple(reversed(selected)))))
        conditioned=edge.compile_optical_edges(graph,data_radius=F(20),**optsettings)
        check('data-conditioned source retains unverified agreement premises',conditioned['status']=='ready' and not conditioned['declaration']['data_cap_verified'] and conditioned['declaration']['required_normalized_root_margins'][1]>0)
        check('actual source cap unresolved without numerical fallback',edge.compile_optical_edges(graph,max_nodes=0,**optsettings)['status']=='unresolved')

    paths=(
        'paper/SELECTED_GEOMETRY_EDGES_INDEPENDENT_AUDIT_V25_2026_09_27.md',
        'experiments/selected_geometry_edges_independent_audit_v25_2026_09_27.py',
        'paper/SELECTED_GEOMETRY_EDGES_V25_2026_09_27.md',
        'risley_lattice/selected_geometry_edges_v25_2026_09_27.py',
        'experiments/selected_geometry_edges_v25_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/selected_geometry_edges_v25.json',
        'risley_lattice/rms_curvature_source_v24_2026_09_27.py',
        'risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'paper/HARDWARE_WEIGHTED_AFFINE_RANK_V24_2026_09_27.md',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py')
    author=json.loads((ROOT/paths[5]).read_text())
    check('final author report and all its source bindings current',author['status']=='PASS' and author['check_count']==55 and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author.get('sources',author.get('source_sha256')).items()))
    report=dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        independent_complete_principal_minor_comparisons=principal_count,
        cross_axis_mass_cancellation_verified=True,same_axis_mass_ratio_verified=True,
        all_six_whole_cell_guards_required=True,original_domains_preserved=True,
        phase_uniform_axis_selection_not_implicitly_compiled=True,
        actual_source_symbolic_binding_verified=True,actual_source_symbolic_samples=4,
        source_binding_verified=False,actual_optical_rank_proved=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/selected_geometry_edges_independent_audit_v25.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
