"""Independent generic coverage audit; optical adapters are source-read only."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import ast
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import profiled_cover_2026_09_27 as cover
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionBuilder
from risley_lattice import profiled_cover_source_2026_09_27 as optical_cover
from risley_lattice import center_extension_compiler_2026_09_27 as optical
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork

Z=((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))


def fixture(kind):
    b=ExpressionBuilder();x=tuple(b.input('q'+str(i)) for i in range(14))
    beta=x[0].square()-x[0]+1 if kind=='gap' else x[0] if kind=='boundary' else x[0].reciprocal() if kind=='domain' else b.constant(F(1,2**90)).reciprocal()
    dag=b.freeze({'beta':beta,'zero':0})
    box={f'q{i}':(F(0),F(0)) for i in range(14)}
    if kind=='gap':box['q0']=(F(0),F(1))
    if kind in ('boundary','domain'):box['q0']=(F(-1),F(1))
    return dag,box,(('beta',('zero',)*4),),(F(0),),(F(0),),Z


def check_tree(state):
    """Independent closed-partition/topology check, no driver helpers."""
    nodes=state['nodes'];seen=set();pending=[]
    def visit(path,expected):
        if path in seen or path not in nodes:return False
        seen.add(path);node=nodes[path]
        if node['path']!=path or node['box']!=expected:return False
        if node['status']=='pending':pending.append(path);return True
        if node['status']=='excluded':return node['exclusion'] is not None
        if node['status']!='split':return False
        cut=node['split'];name=cut['coordinate'];lo,hi=expected[name];mid=(lo+hi)/2
        if not lo<hi or cut['midpoint']!=mid or cut['children']!=(path+'0',path+'1'):return False
        left,right=deepcopy(expected),deepcopy(expected);left[name]=(lo,mid);right[name]=(mid,hi)
        return visit(path+'0',left) and visit(path+'1',right)
    return visit('',state['context']['inputs']) and seen==set(nodes) and set(pending)==set(state['pending']) and len(pending)==len(state['pending'])


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    forbidden=AssertionError('No optical source, record, expression or contractor call authorized')
    with ExitStack() as stack:
        for owner,names in ((ReducedTransferGraph,('__init__','evaluate','observation_constraints','witness_from_theta','output')),
            (PolynomialContractorNetwork,('contract',)),
            (optical,('compile_center_extension','enclose_extension_coefficients','verify_extension_enclosure','evaluate_dag')),
            (optical_cover,('compile_profiled_cover_source','start_optical_profiled_cover','advance_optical_profiled_cover','verify_optical_profiled_cover','_bound_context'))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        args=fixture('gap');start=cover.start_cover(*args,source_tag='generic14')
        check('start is a complete unevaluated fourteen-dimensional cover',start['steps']==0 and start['pending']==('',) and len(start['context']['inputs'])==14 and check_tree(start))
        check('all four native affine coordinates stay free',start['context']['affine_box']==Z)
        check('zero new-work budget preserves root exactly',cover.advance_cover(*args,start,max_steps=0,source_tag='generic14')==start)
        partial=cover.advance_cover(*args,start,max_steps=3,source_tag='generic14')
        done=cover.advance_cover(*args,partial,max_steps=20,source_tag='generic14')
        direct=cover.advance_cover(*args,start,max_steps=23,source_tag='generic14')
        check('positive-gap dependency fixture subdivides before exclusion',done['all_cells_excluded'] and done['split_count']==1 and done['excluded_count']==2)
        check('chunked resume agrees exactly with uninterrupted run',done==direct)
        check('every stored checkpoint independently covers its root',all(check_tree(s) for s in (start,partial,done)))
        check('complete exclusion freshly replays actual generic source',cover.verify_cover(*args,done,source_tag='generic14'))
        check('complete exclusion still claims no physical existence or inferred gap',not done['physical_existence_proved'] and not done['positive_gap_assumed_or_proved'])
        check('FIFO service follows expected root then both siblings',tuple(e['path'] for e in done['events'])==('','','0','1','0','1'))
        check('no LP upper fit removes a cell',all(n['exclusion']['accuracy']['cell_profile_lower']>0 for n in done['nodes'].values() if n['status']=='excluded'))
        restored=cover.decode_checkpoint(cover.encode_checkpoint(partial))
        check('exact checkpoint preserves rational values and container identity',restored==partial and isinstance(restored['pending'],tuple) and isinstance(restored['context']['inputs']['q0'][0],F))
        check('restored checkpoint still replays',cover.verify_cover(*args,restored,source_tag='generic14'))

        ba=fixture('boundary');bs=cover.start_cover(*ba);boundary=cover.advance_cover(*ba,bs,max_steps=22)
        check('threshold-zero boundary is retained',boundary['status']=='unresolved' and not boundary['all_cells_excluded'])
        retained=[boundary['nodes'][p]['box']['q0'] for p in boundary['pending']]
        check('both closed sides covering exact zero remain',any(lo<0==hi for lo,hi in retained) and any(lo==0<hi for lo,hi in retained))
        check('boundary refinement excludes strict neighbors while preserving coverage',boundary['excluded_count']>0 and check_tree(boundary) and cover.verify_cover(*ba,boundary))
        da=fixture('domain');domain=cover.advance_cover(*da,cover.start_cover(*da),max_steps=18)
        check('undefined reciprocal boundary never becomes an exclusion',any(domain['nodes'][p]['box']['q0'][0]<=0<=domain['nodes'][p]['box']['q0'][1] for p in domain['pending']))
        check('domain failure does not starve nonsingular siblings',domain['excluded_count']>0 and check_tree(domain))

        # A singleton still raises precision, and zero caps eventually grow.
        sa=fixture('singleton');settings=dict(bits=32,max_nodes=0,max_operations=0,max_rational_bits=1)
        singleton=cover.advance_cover(*sa,cover.start_cover(*sa,settings=settings),max_steps=14,settings=settings)
        check('singleton safe denominator resolves after independent precision growth',singleton['all_cells_excluded'] and singleton['split_count']==0 and singleton['nodes']['']['precision_round']>0)
        check('resource caps retain same box instead of premature splitting',all(e['path']=='' for e in singleton['events']) and len(singleton['nodes'])==1)
        check('arithmetic caps escape zero initial values',cover._grow(0,0)==0 and cover._grow(0,1)==1 and cover._grow(0,3)==7)
        # Fully four-coordinate LP with exact profile2 and constant coefficients.
        b=ExpressionBuilder();unused=tuple(b.input('q'+str(i)) for i in range(14));out={'zero':0,'one':1}
        lpdag=b.freeze(out);lpbox={name:(F(0),F(0)) for name in lpdag.input_names}
        lprows=tuple(('zero',tuple('one' if j==i else 'zero' for j in range(4))) for i in range(4))+(('zero',('one',)*4),)
        la=(lpdag,lpbox,lprows,(0,0,0,0,10),(0,)*5,((-3,3),)*4)
        ls=dict(max_total_pivots=0,lp_max_rational_bits=1,max_rows=0,max_sign_branches=0)
        frozen=cover.advance_cover(*la,cover.start_cover(*la,settings=ls),max_steps=20,settings=ls)
        lp_events=[e for e in frozen['events'] if e['phase']=='lp'];arith_events=[e for e in frozen['events'] if e['phase']=='arithmetic']
        check('every LP cap grows to solve a fixed positive-gap problem',frozen['all_cells_excluded'] and len(lp_events)>1 and len(arith_events)==1)
        check('coefficient problem remains frozen through all LP retries',len({e['result']['problem_fingerprint'] for e in lp_events})==1)
        check('exact full-box profile2 certificate authorizes final exclusion',frozen['nodes']['']['exclusion']['accuracy']['cell_profile_lower']==2)
        check('pending LP state checkpoint replays after zero-cap construction',cover.verify_cover(*la,frozen,settings=ls))

        # Internal deterministic axis policy: all14 varying widths get service.
        ac=deepcopy(start['context']);ac['inputs']={f'q{i}':(F(0),F(i+1)) for i in range(14)}
        node={'box':deepcopy(ac['inputs'])};axis_order=[]
        for _ in range(15):
            name=cover._split_coordinate(ac,node);axis_order.append(name);lo,hi=node['box'][name];node['box'][name]=(lo,(lo+hi)/2)
        check('normalized longest-side policy visits every nonlinear coordinate',axis_order==[f'q{i}' for i in range(14)]+['q0'])

        # Bounded optional failures cannot authorize exclusion or block fallback.
        cs={'cofactor_settings':{}}
        cstart=cover.start_cover(*args,settings=cs)
        with patch.object(cover.cofactor,'cofactor_cell_attempt',side_effect=RuntimeError('forced optional failure')):
            failed=cover.advance_cover(*args,cstart,max_steps=1,settings=cs)
        check('cofactor exception retains root and advances mandatory fallback',failed['pending']==('',) and failed['nodes']['']['phase']=='arithmetic' and failed['excluded_count']==0)
        check('failure log itself remains coverage-replayable',cover.verify_cover(*args,failed,settings=cs))
        fallback=cover.advance_cover(*args,failed,max_steps=20,settings=cs)
        check('mandatory direct fallback still completes after optional failure',fallback['all_cells_excluded'] and check_tree(fallback))
        # A real cofactor proof contains an immutable compiled DAG in the log.
        b=ExpressionBuilder();x=b.input('x');A=((1,0,1,0),(x,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1));beta=(-125,-125*x-F(17,2),0,-F(17,2),0)
        out={};rn=[]
        for i in range(5):
            name=f'b{i}';cols=tuple(f'a{i}{j}' for j in range(4));out[name]=beta[i]
            for key,v in zip(cols,A[i]):out[key]=v
            rn.append((name,cols))
        ca=(b.freeze(out),{'x':(-1,1)},tuple(rn),(0,1,0,0,0),(F(1,8),)*5,Z)
        accelerated=cover.advance_cover(*ca,cover.start_cover(*ca,settings=cs),max_steps=1,settings=cs)
        check('actual generic correlated gate can exclude in one quantum',accelerated['all_cells_excluded'] and accelerated['nodes']['']['exclusion']['kind']=='cofactor')
        transported=cover.decode_checkpoint(cover.encode_checkpoint(accelerated))
        check('checkpoint handles actual compiled cofactor DAG objects',transported==accelerated and cover.verify_cover(*ca,transported,settings=cs))

        for label,mutate in (('drop frontier',lambda c:c.update(pending=())),('all-excluded flag',lambda c:c.update(all_cells_excluded=True)),('physical claim',lambda c:c.update(physical_existence_proved=True)),('child box',lambda c:c['nodes']['0']['box'].update(q0=(F(0),F(1,4)))),('frozen problem',lambda c:c['nodes']['0']['frozen_rows']['problem'].update(targets=(999,)))):
            changed=deepcopy(partial);mutate(changed)
            check('tampered checkpoint rejected '+label,not cover.verify_cover(*args,changed,source_tag='generic14'))
        for label,changed_args,kwargs in (
            ('targets',args[:3]+((1,),)+args[4:],{}),('allowances',args[:4]+((1,),)+args[5:],{}),
            ('affine box',args[:5]+(((49,200),)+Z[1:],),{}),('source tag',args,{'source_tag':'foreign'}),
            ('settings',args,{'settings':{'bits':128}}),('threshold',args,{'profile_threshold':1})):
            kw={'source_tag':'generic14'};kw.update(kwargs)
            check('changed caller context rejected '+label,not cover.verify_cover(*changed_args,partial,**kw))
        check('checkpoint rejects duplicate dictionary keys',rejects(lambda:cover.decode_checkpoint('["dict",[["x",["scalar",1]],["x",["scalar",2]]]]')))
        check('checkpoint rejects noncanonical rational encoding',rejects(lambda:cover.decode_checkpoint('["fraction","2","4"]')))

    # Optical adapter source inspection only: no placeholder record is supplied.
    tree=ast.parse((ROOT/'risley_lattice/profiled_cover_source_2026_09_27.py').read_text())
    functions={f.name:ast.unparse(f) for f in tree.body if isinstance(f,ast.FunctionDef)}
    check('source wrapper replays exact generic cover before exclusion flag',functions['_wrap'].index('verify_cover(')<functions['_wrap'].index("state['all_cells_excluded']"))
    check('source wrapper rechecks source fingerprint after cover replay',"_fingerprint(graph) != compiled['declaration']['source_fingerprint']" in functions['_wrap'])
    check('source full-domain exclusion requires original declared root box',"excluded and context['full_declared_nonlinear_box']" in functions['_wrap'])
    check('source data premise uses caller radius and same threshold',"_record_context(targets, allowances, len(d['row_keys']), data_radius, profile_threshold)" in functions['_bound_context'])
    check('source resume freshly verifies all actual caller context',"verify_optical_profiled_cover(graph, targets, proof, allowances, initial_inputs=initial_inputs, row_keys=row_keys, data_radius=data_radius, profile_threshold=profile_threshold, settings=settings)" in functions['advance_optical_profiled_cover'])

    sources=('risley_lattice/profiled_cover_2026_09_27.py','risley_lattice/profiled_cover_source_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/affine_fiber_profile_2026_09_27.py',
        'risley_lattice/profile_accuracy_bridge_2026_09_27.py','risley_lattice/cofactor_cell_pipeline_2026_09_27.py',
        'paper/PROFILED_COVER_2026_09_27.md','paper/PROFILED_COVER_SOURCE_2026_09_27.md',
        'paper/PROFILED_COVER_INDEPENDENT_AUDIT_2026_09_27.md','experiments/profiled_cover_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,positive_gap_fixture_steps=done['steps'],
        frozen_LP_retry_events=len(lp_events),singleton_precision_round=singleton['nodes']['']['precision_round'],
        optical_adapter_review='source only; no numerical adapter execution',optical_graphs_constructed=0,
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_programs_evaluated=0,
        optical_forward_calls=0,optical_contractor_visits=0,physical_existence_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/profiled_cover_independent_audit.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent profiled-cover checks; optical adapter source inspection only')


if __name__=='__main__':main()
