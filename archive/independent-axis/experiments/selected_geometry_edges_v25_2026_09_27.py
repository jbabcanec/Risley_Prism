"""Exact nonoptical controls; actual optical construction is symbolic only."""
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
import sympy as s

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import selected_geometry_edges_v25_2026_09_27 as gate
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def family(same=False,pole=False):
    b=arithmetic.ExpressionBuilder();q=b.input('q');z=b.constant(0);o=b.constant(1)
    A=((z,z,o,z),(o,q,o,z),(q,o,o,z),(z,z,z,o)) if same else ((z,z,o,z),(o,q,o,z),(z,z,z,o),(q,o,z,o))
    keys=((0,0),(1,0),(2,0),(0,1)) if same else ((0,0),(1,0),(0,1),(1,1))
    edges=((keys[0],keys[1]),(keys[0],keys[2])) if same else ((keys[0],keys[1]),(keys[2],keys[3]))
    out={};rows=[]
    for i,row in enumerate(A):
        names=tuple('a'+str(i)+':'+str(j) for j in range(4));rows.append(names)
        out.update(zip(names,row))
    if pole:out['unused_original_reciprocal']=q.reciprocal()
    return b.freeze(out),tuple(rows),keys,edges


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    source,rows,keys,edges=family();box={'q':(F(-1,4),F(1,4))}
    opts=dict(sample_count=9,edges=edges,mass_lower=(1,1),mass_upper=(1,1),minor_lower=F(15,16),trace_upper=F(49,16))
    p=gate.enclose_generic_edges(source,box,rows,keys,**opts)
    check('cross-axis whole-cell floor proves',p['status']=='ready' and p['rank_proved'])
    check('quartic edge and all six guards retained',p['compiled']['context']['minor_coefficient_degree']==4 and len(p['guard_intervals'])==6)
    check('exact cross-axis source masses cancel',p['compiled']['context']['determinant_lower']==F(1,16)*F(15,16)**2)
    check('generic provenance never becomes optical',not p['source_binding_verified'] and not p['actual_optical_rank_proved'])
    check('fresh complete generic replay',gate.verify_generic_enclosure(source,box,p,rows,keys,**opts))
    check('sparse original sample count preserved',p['compiled']['context']['sample_count']==9)
    check('original domain prefix survives collection',p['collection']['dag'].nodes[:len(p['compiled']['dag'].nodes)]==p['compiled']['dag'].nodes)
    raw=gate.enclose_generic_edges(source,box,rows,keys,max_collection_operations=0,**opts)
    check('bounded collection falls back transactionally',raw['collection']['status']=='fallback' and raw['collection']['dag']==raw['compiled']['dag'])
    q=s.symbols('q',real=True)
    A=s.Matrix(((0,0,1,0),(1,q,1,0),(0,0,0,1),(q,1,0,1)));G=A.T*A/2
    check('independent symbolic cross-axis determinant identity',s.factor(G.det()-(1-q*q)**2/16)==0)
    probes=0
    for v in (F(k,80) for k in range(-20,21)):
        H=G.subs(q,s.Rational(v.numerator,v.denominator))-s.Rational(p['gram_floor'].numerator,p['gram_floor'].denominator)*s.eye(4)
        for size in range(1,5):
            for ids in combinations(range(4),size):
                assert H.extract(ids,ids).det()>0
                probes+=1
    check('615 independent exact principal-minor floor probes',probes==615)
    ss,rr,kk,ee=family(True);sopts=dict(sample_count=3,edges=ee,mass_lower=(F(3,2),F(1,2)),
        mass_upper=(F(3,2),F(1,2)),minor_lower=F(15,16),trace_upper=F(49,16))
    sp=gate.enclose_generic_edges(ss,box,rr,kk,**sopts)
    check('same-axis edge pair supports full floor with opposite source row',sp['status']=='ready' and sp['rank_proved'])
    check('same-axis opposite source mass retained in formula',sp['compiled']['context']['determinant_lower']==F(15,16)**2/48)
    reversed_edges=(tuple(reversed(edges[0])),edges[1])
    reverse=gate.enclose_generic_edges(source,box,rows,keys,**dict(opts,edges=reversed_edges,orientation=-1))
    check('edge reversal and orientation are consistent',reverse['rank_proved'] and reverse['gram_floor']==p['gram_floor'])
    wrong=gate.enclose_generic_edges(source,box,rows,keys,**dict(opts,orientation=-1))
    check('wrong orientation cannot prove rank',wrong['status']=='ready' and not wrong['rank_proved'])
    hidden=gate.enclose_generic_edges(source,{'q':(-2,2)},rows,keys,**dict(opts,minor_lower=F(1,8),trace_upper=7))
    check('hidden interior rank losses survive whole-cell gate',hidden['status']=='ready' and not hidden['rank_proved'])
    check('hidden rank losses exist at both internal roots',G.subs(q,1).det()==G.subs(q,-1).det()==0)
    for name,change in (('false trace',dict(trace_upper=2)),('false source lower',dict(mass_lower=(F(3,2),1),mass_upper=(2,2))),
        ('false source upper',dict(mass_lower=(F(1,4),F(1,4)),mass_upper=(F(1,2),F(1,2)))),('false minor',dict(minor_lower=2))):
        bad=gate.enclose_generic_edges(source,box,rows,keys,**dict(opts,**change))
        check('each guard blocks a false floor '+name,bad['status']=='ready' and not bad['rank_proved'])
    missing=gate.enclose_generic_edges(ss,box,rr[:-1],kk[:-1],**sopts)
    check('missing opposite source axis retained unresolved',missing['status']=='ready' and not missing['rank_proved'])
    for label,change in (('Boolean orientation',dict(orientation=True)),('Boolean endpoint',dict(edges=(((True,0),(0,0)),edges[1]))),
        ('zero scale',dict(column_scales=(1,0,1,1))),('zero weight',dict(axis_weights=(1,0))),
        ('repeated edge',dict(edges=(edges[0],tuple(reversed(edges[0]))))),('cross-axis single edge',dict(edges=((keys[0],keys[2]),edges[1]))),
        ('nonpositive minor',dict(minor_lower=0)),('reversed mass',dict(mass_lower=(2,1))),('node cap',dict(max_nodes=1))):
        check('invalid full-floor proposal refused '+label,gate.compile_edge_program(source,rows,keys,**dict(opts,**change))['status']=='unresolved')
    forged=deepcopy(p);forged['rank_proved']=1
    check('Boolean integer proof aliases refused',not gate.verify_generic_enclosure(source,box,forged,rows,keys,**opts))
    check('caller weight drift refused',not gate.verify_generic_enclosure(source,box,p,rows,keys,**dict(opts,axis_weights=(F(1,3),F(2,3)))))
    ps,pr,pk,pe=family(pole=True)
    pp=gate.enclose_generic_edges(ps,box,pr,pk,**opts)
    check('unused original pole cannot be canceled away',pp['status']=='unresolved' and not pp['rank_proved'])
    positive=gate.enclose_generic_edges(ps,{'q':(F(1,8),F(1,4))},pr,pk,**opts)
    negative=gate.enclose_generic_edges(ps,{'q':(F(-1,4),F(-1,8))},pr,pk,**opts)
    check('signed nonzero original reciprocal domains both remain valid',positive['rank_proved'] and negative['rank_proved'])
    scaled=gate.enclose_generic_edges(source,box,rows,keys,**dict(opts,column_scales=(2,3,4,5),mass_lower=(16,25),mass_upper=(16,25),minor_lower=F(225,2),trace_upper=60))
    check('column normalization is explicit and retained',scaled['status']=='ready' and scaled['rank_proved'] and scaled['compiled']['context']['column_scales']==(2,3,4,5))

    forbidden=AssertionError('No numerical optical or rotor evaluation is authorized')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_generic_edges',side_effect=forbidden):
        graph=build_reduced_transfer_graph(4);fp=gate._fingerprint(graph)
        oe=(((0,0),(1,0)),((0,1),(2,1)))
        optical=gate.compile_optical_edges(graph,edges=oe)
        check('actual source edge program symbolically compiles',optical['status']=='ready')
        check('actual source fresh symbolic replay passes',gate.verify_optical_edges(graph,optical,edges=oe))
        d=optical['declaration'];pg=optical['program']
        check('all eighteen native coordinates preserved',len(d['input_names'])==14 and d['affine_bounds']==extension.NATIVE_AFFINE_BOX and d['all18_parameters_retained'])
        check('no observations or new nonlinear inputs introduced',pg['dag'].input_names==optical['source']['dag'].input_names)
        check('source binding does not prove proposed optical rank',d['source_binding_verified'] and not d['rank_proved'] and not optical['rank_proved'])
        check('all original source operations remain',pg['dag'].nodes[:len(optical['source']['dag'].nodes)]==optical['source']['dag'].nodes)
        check('actual optical clock and output indices preserved',d['rational_sample_step']==graph.dt and all(r['actual_output_index']==graph.output_indices[r['sample']][r['axis']] for r in d['row_bindings']))
        selected=((2,1),(0,0),(1,0),(0,1));sparse=gate.compile_optical_edges(graph,edges=oe,row_keys=selected)
        check('sparse selected original rows keep order and N',sparse['status']=='ready' and sparse['declaration']['row_keys']==selected and sparse['declaration']['sample_count']==4)
        check('selected source cannot replay as default',not gate.verify_optical_edges(graph,sparse,edges=oe))
        data=gate.compile_optical_edges(graph,edges=oe,data_radius=50)
        check('data agreement cap stays an unverified obligation',data['status']=='ready' and not data['declaration']['data_cap_verified'])
        check('data source cannot replay as universal',not gate.verify_optical_edges(graph,data,edges=oe))
        narrow=deepcopy(graph);narrow.rational_bounds[9]=(F(7,5),F(8,5));narrow.inequalities.append(Constraint('v25:extra',Polynomial.variable(16),'ge'))
        nc=gate.compile_optical_edges(narrow,edges=oe)
        check('native restrictions and extra constraints remain bound',nc['status']=='ready' and nc['declaration']['input_bounds'][9]==(F(7,5),F(8,5)) and not gate.verify_optical_edges(graph,nc,edges=oe))
        bad=deepcopy(optical);bad['declaration']['rank_proved']=True;bad['fingerprint']=gate._digest(bad['declaration'])
        check('self-hashed optical rank overclaim rejected',not gate.verify_optical_edges(graph,bad,edges=oe))
        changed=deepcopy(graph);changed.equalities.pop()
        check('changed physical equation source refused',gate.compile_optical_edges(changed,edges=oe)['status']=='unresolved')
        check('edge endpoints outside selected rows refused',gate.compile_optical_edges(graph,edges=oe,row_keys=((0,0),(1,0)))['status']=='unresolved')
        check('symbolic node budget refusal is transactional',gate.compile_optical_edges(graph,edges=oe,max_nodes=1)['status']=='unresolved')
        full=gate.compile_optical_edges(build_reduced_transfer_graph(200),edges=oe)
        check('full200 source compiles symbolically',full['status']=='ready')
        check('full200 adds no formal observations',len(full['program']['dag'].input_names)==14 and len(full['declaration']['row_keys'])==400)
        check('new edge appendage contains no reciprocal operation',not any(n.op=='reciprocal' for n in full['program']['dag'].nodes[len(full['source']['dag'].nodes):]))
        check('original graph unchanged',gate._fingerprint(graph)==fp)

    paths=('risley_lattice/selected_geometry_edges_v25_2026_09_27.py','experiments/selected_geometry_edges_v25_2026_09_27.py',
        'paper/SELECTED_GEOMETRY_EDGES_V25_2026_09_27.md','risley_lattice/hardware_weighted_affine_rank_v24_2026_09_27.py',
        'risley_lattice/rms_curvature_source_v24_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py','risley_lattice/cofactor_expression_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,exact_generic_principal_minor_comparisons=probes,
        coefficient_minor_degree=4,all_six_whole_cell_guards_required=True,cross_axis_mass_cancellation_verified=True,
        same_axis_opposite_mass_retained=True,original_domain_prefix_retained=True,
        hidden_interior_rank_loss_retained=True,rank_failure_is_not_exclusion=True,all18_source_preserved=True,
        original_source_symbolic_binding_verified=True,numerical_optical_wrapper_implemented=False,
        full200_source_nodes=len(full['source']['dag'].nodes),full200_program_nodes=len(full['program']['dag'].nodes),
        full200_inputs=14,full200_rows=400,actual_optical_rank_proved=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/selected_geometry_edges_v25.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full_source_nodes=report['full200_source_nodes'],
        full_program_nodes=report['full200_program_nodes'],sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
