"""Exact abstract corner controls and source-only formal optical compilation."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import affine_corner_minorant_v14_2026_09_27 as corner
from risley_lattice import seven_degree_affine_corners_v14_2026_09_27 as source
from risley_lattice import seven_degree_residual_minorant_v13_2026_09_27 as oldsource
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import smooth_dag_taylor_2026_09_27 as smooth
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.algebraic_graph import Polynomial,Constraint


def main():
    checks=[];probes=0
    def check(label,condition):
        assert condition,label
        checks.append(label)
    def refuses(call):
        try:call()
        except (ValueError,TypeError):return True
        return False
    b=arithmetic.ExpressionBuilder()
    x,y,w=(b.input(name) for name in ('x','y','w'))
    d,g,p,q=(b.input(name) for name in ('d','g','p','q'))
    f=d+2*g+(1+x.square())*p+3*q
    dag=b.freeze({'f':f});names=('d','g','p','q');retained=('p','q');inner=('x','y','w')
    box=dict(x=(-1,1),y=(-1,1),w=(-1,1),d=(1,2),g=(3,4),p=(-1,1),q=(-2,2))
    Z={name:box[name] for name in names};anchor=dict.fromkeys(inner,0)
    a=dict.fromkeys(inner,0);s={'p':1,'q':3}
    settings=dict(output_name='f',affine_names=names,retained_affine_names=retained,
        inner_names=inner,anchor=anchor,wedge_slopes=a,source_slopes=s)
    c=corner.certify_affine_corner_minorant(dag,box,**settings)
    check('generic full corner certificate ready',c['status']=='ready')
    check('sixteen closed corners retained',len(c['records'])==16 and len(c['corner_proofs'])==16)
    check('common exact corner minorant constant',c['combination']['constant']==6)
    check('original full DAG prefix retained',c['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('fresh numerical proof replay',corner.verify_affine_corner_minorant(dag,box,c,**settings))
    old=partial.certify_partial_minorant(dag,box,output_name='f',inner_names=inner+retained,
        anchor=dict(anchor,p=0,q=0),coefficients=dict(a,**s))
    check('v13 mixed source/wedge remainder is minus three',old['minorant']['half_second_remainder_interval'][0]==-3)
    check('v13 comparison constant is four',old['minorant']['constant']==4)
    check('corner affine minorant is uniformly two stronger',c['combination']['constant']-old['minorant']['constant']==2)
    for X,D,G,P,Q in product((F(j,2) for j in range(-2,3)),(F(1),F(2)),(F(3),F(4)),(F(j,2) for j in range(-2,3)),(F(-2),F(0),F(2))):
        actual=D+2*G+(1+X*X)*P+3*Q
        assert actual>=6+P+3*Q
        probes+=1
    check('three hundred independent exact comparisons',probes==300)
    for X in (F(-1),F(-1,2),F(0),F(1,2),F(1)):
        corners_min=min(D+2*G+(1+X*X)*P+3*Q-P-3*Q for D,G,P,Q in product(*Z.values()))
        assert corners_min==7-X*X
    check('exact16 corner identity checked independently',True)
    # Review regression: coefficient reconstruction would split(D-G)*h
    # into independent D*h-G*h and lose the shared h cancellation.
    bf=arithmetic.ExpressionBuilder()
    X,Y,W,H=(bf.input(n) for n in ('x','y','w','h'))
    D,G,P,Q=(bf.input(n) for n in names)
    factored=bf.freeze({'f':7+(D-G)*H+P*(1+X+2*Y).square()+Q*(X-1).square()+G*W.square()})
    fbox=dict(x=(-F(1,4),F(1,4)),y=(-F(1,8),F(1,8)),w=(-F(1,4),F(1,4)),
        h=(-F(1,4),F(1,4)),d=(1,2),g=(3,4),p=(-2,1),q=(-1,2))
    fcert=corner.certify_affine_corner_minorant(factored,fbox,**dict(settings,
        wedge_slopes={'x':F(1,8),'y':-F(1,4),'w':0},source_slopes={'p':1,'q':1}))
    check('factor-preserving review fixture ready',fcert['status']=='ready')
    for bits,rec in zip(product((0,1),repeat=4),fcert['records']):
        dd,gg,pp,qq=(F(fbox[n][bit]) for n,bit in zip(names,bits))
        expectedV=(7+pp+qq-abs(dd-gg)/4,7+pp+qq+abs(dd-gg)/4)
        expectedG={'x':(2*pp-2*qq,)*2,'y':(4*pp,)*2,'w':(F(0),)*2}
        expectedQ=(min(F(0),pp/4)+min(F(0),qq/16),max(F(0),pp/4)+max(F(0),qq/16)+gg/16)
        check('factor-preserving exact V/G/Q '+str(bits),rec['base_value_interval']==expectedV and
            rec['base_gradient_intervals']==expectedG and rec['half_second_remainder_interval']==expectedQ)
    check('shared-factor common intercept11/4 instead of2',fcert['combination']['constant']==F(11,4))
    check('direct substitution declared',fcert['program']['declaration']['corner_construction']=='direct_original_ancestor_substitution')
    # All source-affine names disappear from selected coefficient/corner ancestors.
    program=c['program'];ad=program['dag']
    for binding in program['declaration']['corner_bindings']:
        active=set();todo=[binding['output_node']]
        while todo:
            j=todo.pop()
            if j not in active:active.add(j);todo.extend(ad.nodes[j].args)
        assert not any(ad.nodes[j].op=='input' and ad.nodes[j].value in names for j in active)
    check('corner derivative ancestry excludes all4 affine inputs',True)
    combine=dict(affine_names=names,affine_box=Z,retained_affine_names=retained,
        inner_names=inner,inner_box={name:box[name] for name in inner},anchor=anchor,
        records=c['records'],wedge_slopes=a,source_slopes=s)
    with patch.object(partial,'certify_partial_minorant',side_effect=AssertionError('No new derivatives')):
        changed=corner.combine_corner_enclosures(**dict(combine,wedge_slopes={'x':1,'y':0,'w':0},source_slopes={'p':0,'q':2}))
    check('all5 slopes change with no derivative calls',changed['wedge_slopes']['x']==1 and changed['source_slopes']=={'p':0,'q':2})
    check('pure recombination retains provenance obligation',not changed['enclosure_provenance_verified'])
    check('source slopes do not change raw corner V',changed['records'][0]['base_value_interval']==c['records'][0]['base_value_interval'])
    check('missing corner refused',refuses(lambda:corner.combine_corner_enclosures(**dict(combine,records=c['records'][:-1]))))
    replaced=list(deepcopy(c['records']));replaced[1]['affine_corner']=replaced[0]['affine_corner']
    check('wrong closed-corner endpoint refused',refuses(lambda:corner.combine_corner_enclosures(**dict(combine,records=replaced))))
    check('wedge and affine variables cannot overlap',refuses(lambda:corner.combine_corner_enclosures(**dict(combine,inner_names=('p','y','w')))))
    corrupt=deepcopy(c);corrupt['records'][0]['base_value_interval']=(100,100)
    check('numerical record mutation refused',not corner.verify_affine_corner_minorant(dag,box,corrupt,**settings))
    corrupt=deepcopy(c);corrupt['enclosure_provenance_verified']=1
    check('Boolean alias refused',not corner.verify_affine_corner_minorant(dag,box,corrupt,**settings))
    check('different common slopes refuse old proof',not corner.verify_affine_corner_minorant(dag,box,c,**dict(settings,source_slopes={'p':2,'q':3})))
    narrow=dict(box,p=(0,1))
    check('different affine box refuses old proof',not corner.verify_affine_corner_minorant(dag,narrow,c,**settings))
    capped=corner.certify_affine_corner_minorant(dag,box,**settings,max_jet_entries=0)
    check('unresolved corner leaves no combined minorant',capped['status']=='unresolved' and capped['combination'] is None)
    singleton=dict(box,d=(1,1),g=(3,3),p=(0,0),q=(0,0))
    single=corner.certify_affine_corner_minorant(dag,singleton,**settings)
    check('singleton four-affine domain keeps16 labels',single['status']=='ready' and len(single['records'])==16)
    check('singleton exact bound',single['combination']['constant']==7)
    badb=arithmetic.ExpressionBuilder();u={n:badb.input(n) for n in ('x','y','w')+names}
    badsource=badb.freeze({'f':u['p'].square()})
    rejected=corner.compile_affine_corner_program(badsource,output_name='f',affine_names=names,affine_box=Z,retained_affine_names=retained)
    check('nonaffine square refused',rejected['status']=='unresolved' and rejected['dag'] is None)
    badb.constant(0).reciprocal();domains=badb.freeze({'f':u['p']+u['x']})
    unresolved=corner.certify_affine_corner_minorant(domains,box,**settings)
    check('canceled or unused original bad domain still refused',unresolved['status']=='unresolved' and unresolved['combination'] is None)
    cap=corner.compile_affine_corner_program(dag,output_name='f',affine_names=names,affine_box=Z,retained_affine_names=retained,max_nodes=1)
    check('compile cap yields no partial DAG',cap['status']=='unresolved' and cap['dag'] is None)
    # A source-coordinate cancellation inside a nonlinear node is exact but
    # its original domain remains present in the prefix.
    cleanb=arithmetic.ExpressionBuilder();v={n:cleanb.input(n) for n in ('x','y','w')+names}
    cancelled=cleanb.freeze({'f':(v['p']*0+1).sqrt()+v['p']})
    cn=corner.compile_affine_corner_program(cancelled,output_name='f',affine_names=names,affine_box=Z,retained_affine_names=retained)
    check('exact canceled affine dependency within root accepted',cn['status']=='ready')

    forbidden=AssertionError('Optical numerical evaluation forbidden')
    patches=[patch.object(ReducedTransferGraph,name,side_effect=forbidden) for name in ('evaluate','witness_from_theta','observation_constraints')]
    patches += [patch.object(obj,name,side_effect=forbidden) for obj,name in (
        (Polynomial,'evaluate'),(arithmetic,'evaluate_dag'),(smooth,'evaluate_smooth_dag'),
        (smooth,'enclose_taylor'),(partial,'certify_partial_minorant'),
        (corner,'certify_affine_corner_minorant'),(oldsource,'certify_residual_minorant'),
        (source,'certify_seven_degree_corner_minorant'))]
    for pch in patches:pch.start()
    try:
        graph=build_reduced_transfer_graph(2);weights=(((1,1),F(1,2)),((0,0),-F(1,2)))
        actual=source.compile_seven_degree_affine_corners(graph,row_weights=weights)
        check('actual source formal corner compilation ready',actual['status']=='ready')
        check('actual source replay',source.verify_seven_degree_affine_corners(graph,actual,row_weights=weights))
        dec=actual['declaration'];orig=actual['residual_source']['dag']
        check('all18 physical symbols plus formal targets retained',len(actual['dag'].input_names)==20 and dec['all18_parameters_retained'])
        check('actual original unclipped prefix identical',actual['dag'].nodes[:len(orig.nodes)]==orig.nodes)
        check('native full four-affine box retained',tuple(dec['affine_box'].values())==((50,200),(2,15),(-5,5),(-5,5)))
        check('actual indexed row associations retained',tuple(r['actual_output_index'] for r in dec['row_bindings'])==(graph.output_indices[1][1],graph.output_indices[0][0]))
        check('physical sine chart restrictions retained',dec['chart_source_tangent_bounds']==actual['residual_source']['declaration']['chart_source_tangent_bounds'])
        check('all16 actual corners present',len(dec['corner_bindings'])==16 and dec['all16_corners_complete'])
        check('no actual exclusion or prior membership claim',not dec['useful_optical_exclusion_proved'] and not dec['native_angular_membership_proved'])
        sub=dict(dec['affine_box'],d_W=(100,110),source_x=(-1,2))
        narrowed=source.compile_seven_degree_affine_corners(graph,row_weights=weights,affine_box=sub)
        check('narrowed four-affine box compiles allcorners',narrowed['status']=='ready' and narrowed['declaration']['affine_box']==sub)
        check('narrowed box replay requires actual caller box',source.verify_seven_degree_affine_corners(graph,narrowed,row_weights=weights,affine_box=sub) and not source.verify_seven_degree_affine_corners(graph,narrowed,row_weights=weights))
        for field,value in (('all16_corners_complete',1),('corner_bindings',()),('affine_box',sub)):
            forged=deepcopy(actual);forged['declaration'][field]=value;forged['fingerprint']=corner._digest(forged['declaration'])
            check('self-hashed source mutation refused '+field,not source.verify_seven_degree_affine_corners(graph,forged,row_weights=weights))
        added=deepcopy(graph);added.inequalities.append(Constraint('v14extra',Polynomial.variable(16),'ge'))
        check('extra source constraint binds replay',not source.verify_seven_degree_affine_corners(added,actual,row_weights=weights))
        invalid=source.compile_seven_degree_affine_corners(graph,row_weights=weights,affine_box=dict(sub,d_W=(49,100)))
        check('out of source affine box refuses DAG',invalid['status']=='unresolved' and invalid['dag'] is None)
        fullweights=tuple(((k,a),F((-1)**a,400)) for k in range(200) for a in (0,1))
        full=source.compile_seven_degree_affine_corners(build_reduced_transfer_graph(200),row_weights=fullweights)
        check('full200 actual source-only compilation succeeds',full['status']=='ready')
        check('full200 targets stay uninstantiated',len(full['dag'].input_names)==418 and len(full['declaration']['target_input_names'])==400)
        check('full20016 corners cover four shared coordinates',len(full['declaration']['corner_bindings'])==16)
        shape=dict(residual_source_nodes=full['residual_source']['node_count'],corner_nodes=full['node_count'],physical_inputs=18,formal_targets=400,actual_rows=400,corners=16)
    finally:
        for pch in reversed(patches):pch.stop()
    files=('risley_lattice/affine_corner_minorant_v14_2026_09_27.py',
        'risley_lattice/seven_degree_affine_corners_v14_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_residual_minorant_v13_2026_09_27.py',
        'risley_lattice/seven_degree_coefficients_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/SEVEN_DEGREE_AFFINE_CORNERS_V14_2026_09_27.md',
        'experiments/seven_degree_affine_corners_v14_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_exact_comparisons=probes,full200=shape,
        abstract_v13_intercept='4',abstract_v14_intercept='6',
        factor_preservation_fixture_intercept='11/4',discarded_coefficient_reconstruction_intercept='2',
        optical_records=0,optical_states=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        actual_optical_minorant_evaluations=0,actual_optical_exclusions_proved=0,
        full18_inverse_proved=False,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_affine_corners_v14_control.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),full200=shape)))


if __name__=='__main__':main()
