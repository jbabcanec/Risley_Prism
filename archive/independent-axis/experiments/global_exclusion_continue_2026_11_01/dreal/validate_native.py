"""Emitted-DAG parity and bounded compiler controls; no generating vector."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from native_smt import build_query,evaluate,rational,NATIVE_NAMES,pi_enclosure
from risley_lattice.decision_clock import forward_point_ideal,assess_point_ideal
import numpy as np


def refuse(call):
    try:call()
    except (ValueError,OverflowError,TypeError):return True
    raise AssertionError('Invalid input accepted')


def candidate_control(query,x,path):
    # Replace only the terminal exterior assertion; retain every optical/data
    # obligation and the original prior. Exact stored point equalities are a
    # parser/compatibility control, never a global recovery query.
    lines=query['smt2'].splitlines()
    assert lines[-2:]==['(check-sat)','(exit)'] and lines[-3].startswith('(assert ')
    lines=lines[:-3]+[f'(assert (= {name} {rational(v)}))' for name,v in zip(NATIVE_NAMES,x)]
    text='\n'.join(lines+['(check-sat)','(exit)'])+'\n'
    if path.exists():raise FileExistsError(path)
    path.write_text(text,encoding='utf-8',newline='\n')
    metadata={k:v for k,v in query.items() if k not in ('smt2','definitions','guards')}
    metadata.update(query_sha256=hashlib.sha256(text.encode()).hexdigest(),
        kind='fixed_blind_candidate_compatibility_control',physical_parameters_fixed=18,
        candidate_exterior_assertion_removed=True,global_recovery_proved=False,
        interpretation='Expected delta-SAT control only; independent interval point validation supplies actual compatibility')
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2))
    return metadata['query_sha256']


if __name__=='__main__':
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    candidate_path=record_path.with_name('candidate.json')
    record=json.loads(record_path.read_text())
    x=json.loads(candidate_path.read_text())['result']['parameters']
    full=build_query(record,x)
    numeric=evaluate(full,x)
    a=np.array([numeric[k] for k in range(len(record['positions']))]).ravel()
    midpoint,radius,margins=forward_point_ideal(x,len(record['positions']))
    difference=abs(a-midpoint)
    assert np.all(difference<=radius),dict(max_difference=float(max(difference)),min_radius=float(min(radius)))
    assessed=assess_point_ideal(x,record['positions'],eta=record['eta'])
    assert assessed['status']=='proved_compatible'
    # The exact emitted decimals round-trip as decimal rationals, not floats.
    decimal_cases=[F(1,1000),F(record['eta']),F(x[0])-F(1,1000),F(x[16])+F(1,1000),*pi_enclosure()[0]]
    for value in decimal_cases:
        literal=rational(value)
        parsed=-F(literal[3:-1]) if literal.startswith('(- ') else F(literal)
        assert parsed==value
    subset=build_query(record,x,indices=(0,1,2,50,100,199),side=(0,'lower'))
    assert len(subset['native_exterior_sides'])==1
    assert subset['input_binding']['native_tolerance']==[1,1000]
    assert sum(line.startswith('(declare-fun ') for line in subset['smt2'].splitlines())==20
    assert '(define-fun e0 ()' not in subset['smt2']
    assert all('((unused Real))' in line for line in subset['smt2'].splitlines() if line.startswith('(define-fun '))
    invalid=dict(empty_indices=refuse(lambda:build_query(record,x,indices=[])),
        duplicate_indices=refuse(lambda:build_query(record,x,indices=[0,0])),
        out_of_range_sample=refuse(lambda:build_query(record,x,indices=[200])),
        invalid_side=refuse(lambda:build_query(record,x,side=(18,'lower'))),
        invalid_tolerance=refuse(lambda:build_query(record,x,tolerance=0)),
        outside_prior=refuse(lambda:build_query(record,[9]+x[1:])),
        nonfinite_parameter=refuse(lambda:build_query(record,[float('nan')]+x[1:])),
        wrong_clock=refuse(lambda:build_query(dict(record,clock='binary64_arange'),x)))
    control_hashes={}
    control_hashes['six_samples']=candidate_control(subset,x,HERE/'native_candidate_6_v2.smt2')
    control_hashes['all200']=candidate_control(full,x,HERE/'native_candidate_200_v2.smt2')
    result=dict(record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        source_hashes=full['source_hashes'],truth_read=False,all200_emitted_outputs_inside_decision_clock_intervals=True,
        max_absolute_dag_vs_interval_midpoint=float(max(difference)),
        min_interval_radius=float(min(radius)),max_interval_radius=float(max(radius)),
        actual_candidate_point_check=assessed,finite_decimal_exact_roundtrips=len(decimal_cases),
        invalid_controls=invalid,all18_native_exterior_sides=len(full['native_exterior_sides']),
        exact_target=[1,1000],declarations=20,unary_dummy_functions=True,
        candidate_control_hashes=control_hashes,global_recovery_proved=False)
    (HERE/'native_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_hashes','actual_candidate_point_check')}))
