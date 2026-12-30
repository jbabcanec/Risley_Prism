"""Export symbolic SMT graph and check syntax/dependency scope without a solver."""
from fractions import Fraction as F
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'risley_lattice/exact_smt_graph.py'
FOLDER=ROOT/'experiments/results/exact_smt_2026_09_16'
spec=importlib.util.spec_from_file_location('standalone_exact_smt_graph',SOURCE)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


def parse(text):
    roots=[];stack=[]
    for token in re.findall(r'\(|\)|[^\s()]+',text):
        if token=='(':
            value=[]
            if stack:stack[-1].append(value)
            else:roots.append(value)
            stack.append(value)
        elif token==')':
            if not stack:raise AssertionError('Unmatched closing parenthesis')
            stack.pop()
        elif stack:stack[-1].append(token)
        else:raise AssertionError('Top-level token outside command')
    if stack:raise AssertionError('Unclosed expression')
    return roots


def free(expression,bound=frozenset()):
    if isinstance(expression,str):
        return set() if expression in bound or expression in ('true','false') or expression.isdigit() else {expression}
    if expression[0]=='let':
        bindings=expression[1];names={row[0] for row in bindings}
        result=set()
        for _,value in bindings:result|=free(value,bound)
        return result|free(expression[2],bound|names)
    if expression[0]=='!':return free(expression[1],bound)
    if expression[0] not in ('+','-','*','/','=','!=','>','>=','<','<=','not','and','or'):
        raise AssertionError('Unexpected SMT expression operation: '+expression[0])
    result=set()
    for child in expression[1:]:result|=free(child,bound)
    return result


def script_dependencies(text):
    known=set();definitions=0;assertions=0
    for command in parse(text):
        op=command[0]
        if op in ('set-logic','set-option','check-sat'):continue
        if op=='declare-fun':
            assert command[2]==[] and command[3]=='Real'
            assert command[1] not in known;known.add(command[1])
        elif op=='define-fun':
            assert command[2]==[] and command[3]=='Real'
            assert free(command[4])<=known,(command[1],free(command[4])-known)
            assert command[1] not in known;known.add(command[1]);definitions+=1
        elif op=='assert':
            assert free(command[1])<=known,free(command[1])-known
            assertions+=1
        else:raise AssertionError('Unexpected SMT command: '+op)
    return definitions,assertions


def main():
    started=time.monotonic();checks=[]
    def check(ok,name):checks.append(dict(check=name,passed=bool(ok)))
    x=module.export_graph([1],prefix='x_');z=module.export_graph([1],prefix='z_')
    for label,graph in (('x',x),('z',z)):
        definitions,assertions=script_dependencies(graph['smt2'])
        metadata=graph['metadata'];stats=metadata['statistics']
        check(definitions==stats['named_polynomial_definitions'] and assertions==stats['assertions'],label+':command_counts')
        check(metadata['instance_prefix']==label+'_',label+':prefix_metadata')
        check(len(graph['physical_variables'])==18 and len(graph['auxiliary_variables'])==30,label+':all18_plus30_unique_auxiliaries')
        check(len(graph['shared_variables'])==7,label+':four_caps_two_observations_allowance')
        body=parse(graph['body_with_local_definitions'])
        check(len(body)==1 and free(body[0])==set(graph['quantified_instance_variables']+graph['shared_variables']),
              label+':nested_let_body_has_exact_expected_free_variables')
        check('(check-sat)' not in graph['smt2'],label+':no_backend_query_command_in_reusable_graph')
        root_names={name for name,role in metadata['declarations'].items() if role=='positive_optical_root'}
        root_positive={entry['left'] for entry in metadata['constraints'] if entry['relation']=='>' and entry['right']=='0'}
        check(root_names<=root_positive and len(root_names)==18,label+':all18_root_branches_strictly_positive')
        check(sum(entry['label'].endswith(':square') for entry in metadata['constraints'])==18,label+':all18_root_equations')
        check(sum(entry['label'].endswith(':local_transfer') for entry in metadata['constraints'])==6,label+':six_local_position_equalities')
        check(sum('observation_lower' in entry['label'] or 'observation_upper' in entry['label']
                  for entry in metadata['constraints'])==4,label+':all_four_observation_bands')
    check(set(x['quantified_instance_variables']).isdisjoint(z['quantified_instance_variables']), 'instances:disjoint_quantified_symbols')
    check(x['shared_variables']==z['shared_variables'],'instances:identical_shared_symbols')
    check(x['metadata']['coordinate_prior']['profile']=='original_binary64','prior:original_literal_glass_domain')
    check(module.rational(F(-3,7))=='(- (/ 3 7))','exact_rational_serialization')
    try:module.export_graph([1],eta=0.01)
    except TypeError:check(True,'reject_silent_float_allowance')
    else:check(False,'reject_silent_float_allowance')
    check(not any(name in sys.modules for name in ('numpy','scipy','z3','cvc5','risley_lattice','core')),
          'execution:no_solver_or_optical_package_import')
    FOLDER.mkdir(parents=True,exist_ok=True)
    (FOLDER/'sample_1.smt2').write_text(x['smt2'],encoding='utf-8')
    (FOLDER/'sample_1.graph.json').write_text(json.dumps(x,indent=2),encoding='utf-8')
    report=dict(passed=all(row['passed'] for row in checks),checks=checks,statistics=x['metadata']['statistics'],
                source_hashes=dict(x['metadata']['source_hashes'],**{'experiments/exact_smt_graph_check.py':
                    hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}),
                output_hashes={name:hashlib.sha256((FOLDER/name).read_bytes()).hexdigest() for name in
                               ('sample_1.smt2','sample_1.graph.json')},seconds=time.monotonic()-started,
                backend_invocations=0,optical_model_evaluations=0,inverse_solver_calls=0,archive_records_read=0,
                scope='Symbolic export, S-expression syntax/dependency and quantifier-body scope controls; no backend parser/typecheck, satisfiability result, or full optical equivalence proof.')
    (FOLDER/'graph_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('passed','statistics','seconds','backend_invocations')}))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
