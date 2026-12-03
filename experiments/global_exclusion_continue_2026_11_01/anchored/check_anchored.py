"""Bounded observation-only controls and exact source-eliminated queries."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from risley_lattice import anchored_exterior as anchored
from risley_lattice import exact_smt_graph as optical
from risley_lattice import exact_real_backend as backend
from risley_lattice import exterior_relaxation as relaxation
DISCOVERY=ROOT/'experiments/global_recovery_2026_11_01/discovery'


def inputs():
    path=DISCOVERY/'record.json'
    raw=path.read_bytes();record=json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    assert digest=='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    result=json.loads((DISCOVERY/'candidate.json').read_text())
    assert result['record_sha256']==digest
    return ([[F(v) for v in row] for row in record['positions']],
            [F(v) for v in result['result']['parameters']],F(record['eta']),F(record['tolerance']),digest)


def write(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2))


def arithmetic(op,args):
    if op=='+':return sum(args,F(0))
    if op=='-':return args[0]-args[1]
    if op=='*':
        value=F(1)
        for a in args:value*=a
        return value
    raise ValueError(op)


def controls():
    y,x,eta,tau,digest=inputs()
    indices=[0,1,2,50,100,199]
    graph=optical.export_graph(indices,prefix='anchored_',observations={k:y[k] for k in indices},eta=eta)
    meta=graph['metadata']
    parts=anchored._transfer_parts(meta)
    expressions=anchored._Expressions()
    coeffs=anchored._compose(meta,expressions)
    rng=random.Random(20261101)
    traces=0
    for trial in range(20):
        values={}
        for stages in parts.values():
            for p in stages:
                for name in ('r','E','B'):values[p[name]]=F(rng.randrange(1,10),rng.randrange(1,10))
                for name in ('X','Xnext'):values[p[name]]=F(rng.randrange(-10,11),rng.randrange(1,10))
                for name in ('Z','D'):values[p[name]]=F(rng.choice([-1,1])*rng.randrange(1,10),rng.randrange(1,10))
                values[p['geometry']]=F(rng.randrange(2,20),rng.randrange(1,10))
        for axis in ('x','y'):
            values[meta['physical_symbol_mapping']['b_'+axis]]=F(rng.randrange(-5,6),10)
        for row in expressions.rows:
            args=[values[c] if c in values else F(c) for c in row['children']]
            values[row['name']]=arithmetic(row['op'],args)
        outputs={}
        sources={'x':F(rng.randrange(-50,51),10),'y':F(rng.randrange(-50,51),10)}
        for key,stages in parts.items():
            axis,k=key
            position=sources[axis]+6*values[meta['physical_symbol_mapping']['b_'+axis]]
            for p in stages:
                L=values[p['Z']]*values[p['D']]
                M=values[p['r']]*values[p['E']]*values[p['B']]
                O=3*values[p['r']]*values[p['E']]*values[p['X']]+values[p['geometry']]*values[p['Xnext']]*values[p['D']]
                position=(M*position+O)/L
            row=coeffs[key]
            assert position==(values[row['M']]*sources[axis]+values[row['Q']])/values[row['L']]
            outputs[key]=position;traces+=1
        for axis in ('x','y'):
            row=coeffs[(axis,0)]
            denominator=values[row['M']]
            numerator=values[row['L']]*outputs[(axis,0)]-values[row['Q']]
            assert denominator>0 and numerator/denominator==sources[axis]
            assert -5*denominator<=numerator<=5*denominator
            for k in indices:
                current=coeffs[(axis,k)]
                assert denominator*values[current['L']]*outputs[(axis,k)]==values[current['M']]*numerator+denominator*values[current['Q']]
    q=anchored.build_anchored_exterior_query(y,eta=eta,candidate=x,tolerance=tau,
        exterior_sample_indices=indices,side=None)
    declarations=backend._commands(q['smt2'],'QF_NRA')
    assert len(declarations)==q['graph_audit']['declarations']
    assert len(q['native_exterior_sides'])==36
    assert 'anchored_source_x' not in q['smt2'] and 'anchored_source_y' not in q['smt2']
    for record in meta['records']:
        for axis in record['axes']:
            for eliminated in axis['local_positions'][:-1]:
                assert eliminated not in declarations
            assert axis['output_symbol'] in declarations
    retained=set(q['graph_audit']['preserved_original_constraints'])
    expected={row['label'] for row in meta['constraints'] if any(row['label'].endswith(s) for s in
              (':square',':positive',':forward',':intersection',':observation_lower',':observation_upper'))}
    assert expected <= retained
    assert not q['graph_audit']['omitted_determinant_or_rank_branches']
    invalid=0
    for extra in (dict(anchors=(0,200)),dict(anchors=(0,)),dict(side=(18,'lower')),dict(grid='binary64')):
        try:
            anchored.build_anchored_exterior_query(y,eta=eta,candidate=x,tolerance=tau,
                exterior_sample_indices=indices,**extra)
        except (ValueError,TypeError):invalid+=1
        else:raise AssertionError(extra)
    result=dict(exact_generated_composition_traces=traces,exact_anchor_reconstructions=40,
        signed_nonzero_transfer_denominators_tested=True,positive_anchor_denominator=True,
        every_original_optical_branch_guard_preserved=True,all36_exterior_sides_present=True,
        two_source_variables_and_all_internal_positions_eliminated=True,
        negative_input_controls=invalid,query_parse_passed=True,
        record_sha256=digest,truth_files_read=False,source_hashes=q['source_hashes'])
    write('controls.json',result)
    print(json.dumps(result))


def solve(args):
    y,x,eta,tau,digest=inputs()
    indices=[int(v) for v in args.indices.split(',')]
    anchors=tuple(int(v) for v in args.anchors.split(','))
    j,direction=args.side.split(':');side=(int(j),direction)
    started=time.perf_counter()
    query=anchored.build_anchored_exterior_query(y,eta=eta,candidate=x,tolerance=tau,
        exterior_sample_indices=indices,anchors=anchors,side=side,lift_definitions=not args.no_lift,
        geometry_mode=args.geometry,geometry_rows=[('x',50),('y',100)] if args.geometry!='source_only' else None)
    if args.cuts:
        source=DISCOVERY/'record_cuts.py'
        spec=importlib.util.spec_from_file_location('anchored_data_cuts',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        cert_path=DISCOVERY/'record_cuts.json';certificate=json.loads(cert_path.read_text())
        graph=optical.export_graph(indices,prefix='anchored_',observations={k:y[k] for k in indices},eta=eta)
        supplement=module.assertions(certificate,graph['metadata'],eta,source_observations=y)
        query['smt2']+='\n'.join(supplement['assertions'])+'\n'
        query['query_sha256']=hashlib.sha256(query['smt2'].encode()).hexdigest()
        query['data_derived_cuts']={k:v for k,v in supplement.items() if k!='assertions'}
        query['source_hashes'].update(certificate['source_hashes'])
        for path in (source,cert_path):query['source_hashes'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    stem=f'side_{j}_{direction}_samples_'+ '-'.join(map(str,indices))+'_anchor_'+ '-'.join(map(str,anchors))
    stem+=('_inline' if args.no_lift else '_lifted')+('_cuts' if args.cuts else '')
    if args.geometry!='source_only':stem+='_'+args.geometry
    query_path=HERE/(stem+'.smt2');query_path.write_bytes(query['smt2'].encode())
    compile_seconds=time.perf_counter()-started
    result=backend.solve_smt2(query['smt2'],logic='QF_NRA',model_names=query['model_names'],
        timeout_ms=args.timeout,memory_mb=512,hard_wall_seconds=min(60,(args.timeout+999)//1000+3))
    metadata={k:v for k,v in query.items() if k!='smt2'}
    value=dict(query=metadata,backend=result,compile_seconds=compile_seconds,
        total_seconds=time.perf_counter()-started,record_sha256=digest,
        truth_files_read=False,source_coordinates_calibrated=False,
        original_native_side_excluded=result['status']=='unsat' and args.geometry=='source_only',
        selected_geometry_branch_excluded=result['status']=='unsat',global_recovery_proved=False)
    write(stem+'.json',value)
    print(json.dumps(dict(query=stem,status=result['status'],seconds=value['total_seconds'],reason=result.get('reason'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--side')
    parser.add_argument('--indices',default='0,1,2,50,100,199')
    parser.add_argument('--anchors',default='0,0')
    parser.add_argument('--no-lift',action='store_true')
    parser.add_argument('--cuts',action='store_true')
    parser.add_argument('--timeout',type=int,default=5000)
    parser.add_argument('--geometry',choices=['source_only','nonsingular','singular'],default='source_only')
    args=parser.parse_args()
    solve(args) if args.side else controls()
