"""Abstract nonlinear cofactor comparisons; no optical model evaluation."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import cofactor_expression_2026_09_27 as cofactor
from risley_lattice import cofactor_taylor_2026_09_27 as gate
from risley_lattice import profile_accuracy_bridge_2026_09_27 as bridge
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph

Z = ((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))


def fixture(kind='radical'):
    b = arithmetic.ExpressionBuilder()
    x = b.input('x')
    if kind == 'radical':
        f = (1+x).sqrt()+(1-x).sqrt()-F(31,16)
    elif kind == 'crossing':
        f = x
    elif kind == 'boundary':
        f = b.constant(F(1,64))
    elif kind == 'rank_zero':
        f = b.constant(1)
    else:
        raise ValueError(kind)
    out, rows = {}, []
    for i in range(5):
        beta, names = 'beta'+str(i), tuple('A'+str(i)+':'+str(j) for j in range(4))
        out[beta] = -(sum(Z[i],F(0))/2) if i<4 else -f
        for j,name in enumerate(names):
            out[name] = int(i==j) if kind!='rank_zero' else 0
        rows.append((beta,names))
    return b,b.freeze(out),tuple(rows),out


def main():
    checks = []
    def check(label,condition):
        assert condition,label
        checks.append(label)
    forbidden = AssertionError('Numerical optical path forbidden')
    patches = [patch.object(ReducedTransferGraph,name,side_effect=forbidden)
               for name in ('evaluate','witness_from_theta','observation_constraints')]
    for p in patches: p.start()
    try:
        b,dag,rows,out = fixture()
        box = {'x':(-F(1,4),F(1,4))}
        targets = (F(0),)*5
        allowances = (F(0),)*4+(F(1,64),)
        support = tuple(range(5))
        args = (dag,box,rows,targets,allowances,Z,support)
        direct = cofactor.evaluate_cofactor_program(*args)
        check('natural cofactor cannot exclude nonlinear shared family',
              direct['status']=='ready' and direct['verdict']=='unresolved')
        ev = arithmetic.evaluate_dag(dag,box)
        problem = bridge.problem_from_evaluation(dag,box,ev,rows,targets,Z,allowances)['problem']
        lp = fiber.profile_interval_fiber(problem)
        accuracy = bridge.certify_profile_accuracy(problem,lp)
        check('independent coefficient profile lower remains zero',accuracy['cell_profile_lower']==0)
        result = gate.enclose_cofactor_taylor(*args)
        check('Taylor excludes same entire nonlinear family',
              result['status']=='ready' and result['whole_cell_exclusion_proved'])
        check('strict surplus exceeds exact analytic lower1/64',max(result['signed_surplus_lower'])>F(1,64))
        check('whole-source Taylor proof freshly replays',gate.verify_cofactor_taylor(*args,result))
        check('all affine priors unchanged',result['compiled']['context']['affine_box']==Z)
        check('no extra spatial charge or existence claim',
              result['extra_spatial_error']==0 and not result['physical_existence_proved'])
        check('only smooth C and cofactors are differentiated',
              result['selected_output_names']==gate.SELECTED_OUTPUTS)
        check('zero cofactor absolute seams do not prevent Taylor',result['cofactor_absolute_upper'][:4]==(0,0,0,0))
        # An exact fit at the middle defeats both signs, despite strict neighbors.
        for kind in ('crossing','boundary','rank_zero'):
            _,other,r,_ = fixture(kind)
            proof = gate.enclose_cofactor_taylor(other,box,r,targets,allowances,Z,support)
            check('retain '+kind,not proof['whole_cell_exclusion_proved'])
            check('replay '+kind,gate.verify_cofactor_taylor(other,box,r,targets,allowances,Z,support,proof))
        at = gate.enclose_cofactor_taylor(*args,profile_threshold=1)
        check('effective observation threshold retains compatible broad band',not at['whole_cell_exclusion_proved'])
        # Native prior radii are independent of the optical tolerance threshold.
        mixed = (0,5,6,7,8)
        prior = gate.enclose_cofactor_taylor(dag,box,rows,targets,allowances,Z,mixed,profile_threshold=2)
        check('native prior radii are never threshold-widened',
              prior['selected_band_radii'][1:]==tuple((hi-lo)/2 for lo,hi in Z))
        formal = cofactor.compile_cofactor_program(dag,rows,None,None,Z,support,formal_data=True)
        full = dict(box)
        full.update(zip(formal['context']['formal_target_inputs'],targets))
        full.update(zip(formal['context']['formal_allowance_inputs'],allowances))
        formal_result = gate.enclose_cofactor_taylor(dag,full,rows,None,None,Z,support,
                                                    formal_data=True,compiled=formal)
        check('formal singleton data gives identical strict margin',
              formal_result['signed_surplus_lower']==result['signed_surplus_lower'])
        changed = dict(full)
        changed[formal['context']['formal_target_inputs'][0]]=(-1,1)
        check('non-singleton formal targets refused',not gate.enclose_cofactor_taylor(
            dag,changed,rows,None,None,Z,support,formal_data=True,compiled=formal)['whole_cell_exclusion_proved'])
        changed = dict(full)
        changed[formal['context']['formal_allowance_inputs'][0]]=-1
        check('negative formal allowance refused',not gate.enclose_cofactor_taylor(
            dag,changed,rows,None,None,Z,support,formal_data=True,compiled=formal)['whole_cell_exclusion_proved'])
        for kwargs in (dict(max_operations=0),dict(max_jet_entries=0),dict(max_nodes=1)):
            limited = gate.enclose_cofactor_taylor(*args,**kwargs)
            check('resource refusal retains '+str(kwargs),not limited['whole_cell_exclusion_proved'])
        badcenter = {'x':1}
        check('out-of-box center refused',not gate.enclose_cofactor_taylor(*args,center=badcenter)['whole_cell_exclusion_proved'])
        b.constant(-1).sqrt()
        bad = b.freeze(out)
        broken = gate.enclose_cofactor_taylor(bad,box,rows,targets,allowances,Z,support)
        check('unused original invalid root cannot be canceled away',not broken['whole_cell_exclusion_proved'])
        for key,value in (('whole_cell_exclusion_proved',False),('physical_existence_proved',True),
                          ('band_error_upper',F(0)),('selected_band_radii',(F(0),)*5)):
            forged = deepcopy(result); forged[key]=value
            check('reject changed certificate '+key,not gate.verify_cofactor_taylor(*args,forged))
        check('reject changed actual target',not gate.verify_cofactor_taylor(
            dag,box,rows,(F(1),)*5,allowances,Z,support,result))
        check('reject changed actual threshold',not gate.verify_cofactor_taylor(*args,result,profile_threshold=1))
        check('reject changed actual input box',not gate.verify_cofactor_taylor(
            dag,{'x':(-F(1,8),F(1,8))},rows,targets,allowances,Z,support,result))
    finally:
        for p in reversed(patches): p.stop()
    paths = ('risley_lattice/cofactor_taylor_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/COFACTOR_TAYLOR_2026_09_27.md',
        'experiments/cofactor_taylor_control_2026_09_27.py')
    report = dict(status='PASS',check_count=len(checks),checks=checks,
        natural_cofactor_excludes=False,independent_coefficient_profile_lower='0',
        Taylor_surplus_lower=str(max(result['signed_surplus_lower'])),
        strict_analytic_surplus_lower='1/64',
        optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_taylor_control.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),surplus=report['Taylor_surplus_lower'])))


if __name__=='__main__': main()
