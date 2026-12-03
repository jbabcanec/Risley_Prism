"""Independent exact replay of saved global LP bounds; no solver/model calls.

Uses only the Python standard library. This does not import poly_dual or any
Risley module. It independently reconstructs the dual constant, sparse residual,
and its signed support over the finite box, from saved coefficients/multipliers.
"""
from collections import Counter
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

START=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'experiments/results/algebraic_2026_09_16'
OUTPUT=FOLDER/'global_bounds_audit.json'
WATCHDOG=threading.Timer(90.,lambda:os._exit(124))
WATCHDOG.daemon=True;WATCHDOG.start()


def rational(value):
    if isinstance(value,dict):
        return F(int(value['numerator']),int(value['denominator']))
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('Nonfinite saved scalar')
        return F.from_float(value)
    return F(value)


def encoded(value):
    return dict(numerator=str(value.numerator),denominator=str(value.denominator))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decoded_row(row,dimension):
    result={}
    for index,value in row:
        assert isinstance(index,int) and 0<=index<dimension
        result[index]=result.get(index,F(0))+rational(value)
    return [(index,value) for index,value in result.items() if value]


def audit_study(stem,expected_records,expected_certificates):
    started=time.monotonic()
    path=FOLDER/(stem+'.json')
    source=json.loads(path.read_text(encoding='utf-8'))
    lp_path=FOLDER/(stem+'.lp.json.gz')
    assert digest(lp_path)==source['lp_sha256'],'Shared LP hash mismatch'
    with gzip.open(lp_path,'rt',encoding='utf-8') as stream:lp=json.load(stream)
    assert lp['schema']=='risley.quadratic_outer_lp.v1'
    dimension=len(lp['names'])
    box=[(rational(a),rational(b)) for a,b in lp['bounds']]
    assert len(box)==dimension and all(a<=b for a,b in box)
    eq=[decoded_row(row,dimension) for row in lp['eq_rows']]
    ub=[decoded_row(row,dimension) for row in lp['ub_rows']]
    er=list(map(rational,lp['eq_rhs']));ur=list(map(rational,lp['ub_rhs']))
    assert len(eq)==len(er) and len(ub)==len(ur)
    centers=list(map(rational,lp['centers']));scales=list(map(rational,lp['scales']))
    assert len(centers)==len(scales) and all(s>0 for s in scales)
    records=source['records']
    assert len(records)==expected_records
    summaries=[];intervals=[[F(-1),F(1)] for _ in range(18)]
    for record_index,record in enumerate(records):
        certificate=record.get('certificate')
        if certificate is None:continue
        index=record['index'];sense=record['sense']
        assert 0<=index<18 and sense in ('lower','upper')
        assert record['name']==lp['names'][index]
        assert certificate['verified'] and certificate['sense']==sense
        prefix=record.get('ub_rows',len(ub))
        assert isinstance(prefix,int) and 0<=prefix<=len(ub)
        em=list(map(rational,record['multipliers']['equalities']))
        um=list(map(rational,record['multipliers']['inequalities']))
        assert len(em)==len(eq) and len(um)==prefix
        assert all(value>=0 for value in um)
        # Reconstruct c-lambda*Aeq +/- mu*Aub, and the dual constant.
        residual={index:F(1)};constant=F(0)
        for multiplier,row,rhs in zip(em,eq,er):
            if not multiplier:continue
            constant+=multiplier*rhs
            for column,coefficient in row:
                residual[column]=residual.get(column,F(0))-multiplier*coefficient
        sign=-1 if sense=='lower' else 1
        for multiplier,row,rhs in zip(um,ub,ur):
            if not multiplier:continue
            constant+=sign*multiplier*rhs
            for column,coefficient in row:
                residual[column]=residual.get(column,F(0))-sign*multiplier*coefficient
        correction=F(0)
        for column,coefficient in residual.items():
            a,b=box[column]
            values=(coefficient*a,coefficient*b)
            correction+=min(values) if sense=='lower' else max(values)
        bound=constant+correction
        assert bound==rational(certificate['exact_bound']),'Exact bound mismatch'
        assert constant==rational(certificate['dual_constant']),'Dual constant mismatch'
        assert correction==rational(certificate['box_correction']),'Box residual support mismatch'
        if certificate['bound'] is not None:
            display=rational(certificate['bound'])
            assert display<=bound if sense=='lower' else display>=bound
        assert certificate['feasible_existence_proved'] is False
        endpoint=0 if sense=='lower' else 1
        intervals[index][endpoint]=(max(intervals[index][0],bound) if sense=='lower'
                                    else min(intervals[index][1],bound))
        summaries.append(dict(record_index=record_index,index=index,name=record['name'],sense=sense,
                              inequality_prefix=prefix,proposal_status=record['proposal']['status'],
                              proposal_success=record['proposal']['success'],
                              exact_bound=encoded(bound),matched=True,
                              nonzero_equality_multipliers=sum(bool(x) for x in em),
                              nonzero_inequality_multipliers=sum(bool(x) for x in um)))
    assert len(summaries)==expected_certificates
    assert all(pair==[F(-1),F(1)] for pair in intervals),'Unexpected saved-prior tightening'
    assert len(source['coordinate_bounds'])==18
    for coordinate in source['coordinate_bounds']:
        index=coordinate['index']
        if 'normalized_lower' in coordinate:
            assert rational(coordinate['normalized_lower'])==-1
            assert rational(coordinate['normalized_upper'])==1
        else:
            assert rational(coordinate['transformed_lower'])==centers[index]-scales[index]
            assert rational(coordinate['transformed_upper'])==centers[index]+scales[index]
            assert rational(coordinate['exact_width_fraction'])==1
        assert coordinate['fraction_of_encoded_outer_prior_width']==1.
    source_matches={name:(digest(ROOT/name)==sha if (ROOT/name).is_file() else False)
                    for name,sha in source['source_hashes'].items()}
    return dict(study=stem,record_count=len(records),certificates_replayed=len(summaries),
                records_without_certificate=len(records)-len(summaries),
                proposal_status_counts=dict(Counter(str(r['proposal']['status']) for r in records)),
                completed_flag=source['complete'],planned_objectives=source.get('planned_objectives'),
                completed_objectives=source.get('completed_objectives'),
                original_run_numerical_seconds=source['numerical_seconds'],
                lp_variables=dimension,lp_equalities=len(eq),lp_inequalities=len(ub),
                report_sha256=digest(path),lp_sha256=digest(lp_path),lp_hash_matches_report=True,
                source_files_matching_recorded_hash=source_matches,
                exact_prior_intervals_unchanged=True,certificates=summaries,
                seconds=time.monotonic()-started)


def main():
    payload=dict(complete=False,passed=False,hard_wall_seconds=90,
                 independent_arithmetic='Python Fraction; direct sparse dual sum and min/max box support',
                 imported_solver_or_model_modules=False,lp_solves=0,optical_model_evaluations=0,
                 studies=[],python=sys.version,
                 scope='Serialized LP certificate replay only; no new physical existence or inverse claim')
    def write():
        payload['elapsed_seconds']=time.monotonic()-START
        OUTPUT.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    write()
    try:
        for stem,records,certificates in (('projective_global_m10',40,9),('optical_global_m10',32,32)):
            study=audit_study(stem,records,certificates)
            payload['studies'].append(study);write()
            print(json.dumps(dict(study=stem,certificates_replayed=study['certificates_replayed'],
                                  seconds=study['seconds'])),flush=True)
        warm=payload['studies'][1]
        assert not warm['completed_flag'] and warm['planned_objectives']==36 and warm['completed_objectives']==32
        payload.update(complete=True,passed=True,total_certificates_replayed=41,
                       highs_proposal_review=dict(
                           lower_equality_sign='row_dual',upper_equality_sign='-row_dual',
                           inequality_sign='max(0,-row_dual) for both senses',
                           status_independent_certificate_valid=True,
                           reason='Any finite signed equality and nonnegative inequality multipliers give a valid bound after exact residual support over the finite box',
                           numerical_dual_or_primal_valid_flags_required=False,
                           feasibility_or_optimality_claim=False),
                       source_hashes={name:digest(ROOT/name) for name in
                                      ('experiments/global_bounds_audit.py','risley_lattice/highs_proposals.py')})
        write()
    except Exception as error:
        payload['error']=repr(error);write();raise
    print(json.dumps(dict(passed=True,total_certificates_replayed=41,
                         elapsed_seconds=payload['elapsed_seconds'],output=str(OUTPUT))),flush=True)


if __name__=='__main__':
    try:main()
    finally:WATCHDOG.cancel()
