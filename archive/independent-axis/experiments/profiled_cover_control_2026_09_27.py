"""Generic exact cover controls. No optical DAG/model/record is evaluated."""
import hashlib
import json
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import profiled_cover_2026_09_27 as cover

OUT = ROOT/'experiments/results/universal_attack_2026_09_27/profiled_cover_control.json'
Z = ((F(50), F(200)), (F(2), F(15)), (F(-5), F(5)), (F(-5), F(5)))
CHECKS = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def make(beta_builder, box=None):
    b = arithmetic.ExpressionBuilder(); x = b.input('x'); zero = b.constant(0)
    beta = beta_builder(b, x)
    dag = b.freeze({'beta': beta, 'zero': zero})
    return (dag, {'x': (F(-1), F(1))} if box is None else box,
            (('beta', ('zero',)*4),), (F(0),), (F(0),), Z)


def execute(args, steps, **kw):
    initial = cover.start_cover(*args, **kw)
    result = cover.advance_cover(*args, initial, max_steps=steps, **kw)
    check('replay '+str(len(CHECKS)), cover.verify_cover(*args, result, **kw))
    return result


def partition_check(state):
    """Independent geometric replay, without the author's transition helper."""
    nodes = state['nodes']; todo = [('', state['context']['inputs'])]; seen = set()
    pending = set(state['pending']); leaves = set()
    while todo:
        path, box = todo.pop(); assert path not in seen; seen.add(path)
        node = nodes[path]; assert node['box'] == box
        if node['status'] == 'split':
            s = node['split']; name = s['coordinate']; lo, hi = box[name]; mid = s['midpoint']
            assert lo < mid < hi and mid == (lo+hi)/2
            assert s['children'] == (path+'0', path+'1')
            left, right = deepcopy(box), deepcopy(box)
            left[name], right[name] = (lo, mid), (mid, hi)
            todo.extend(((path+'0', left), (path+'1', right)))
        else:
            leaves.add(path)
            assert node['status'] == ('pending' if path in pending else 'excluded')
    return seen == set(nodes) and pending <= leaves and len(pending) == len(state['pending'])


def main():
    # Start is structural and may safely be used by a separately checked source adapter.
    args = make(lambda b, x: x-x+1)
    with patch.object(arithmetic, 'evaluate_dag', side_effect=AssertionError('start evaluated')):
        initial = cover.start_cover(*args)
    check('start performs no expression evaluation', initial['steps'] == 0)
    check('zero work retains complete parent', cover.advance_cover(*args, initial, max_steps=0) == initial)
    state = execute(args, 80)
    check('dependency-losing direct interval fallback finishes a positive-gap cover', state['all_cells_excluded'])
    check('positive gap requires actual subdivisions', state['split_count'] >= 3)
    check('independent exact split union replay', partition_check(state))
    check('four native affine intervals remain unchanged', state['context']['affine_box'] == Z)
    check('no physical witness claim', state['physical_existence_proved'] is False)
    check('no gap hypothesis inferred', state['positive_gap_assumed_or_proved'] is False)

    a = cover.advance_cover(*args, initial, max_steps=3)
    a = cover.decode_checkpoint(cover.encode_checkpoint(a))
    resumed = cover.advance_cover(*args, a, max_steps=77)
    check('exact checkpoint resume equals uninterrupted traversal', resumed == state)
    check('codec retains exact rationals and container types', cover.decode_checkpoint(cover.encode_checkpoint(state)) == state)
    check('both children reserved before stop', len(a['pending']) >= 2 and partition_check(a))

    for key, replacement in (('pending', ('foreign',)), ('coverage_complete', False),
                             ('all_cells_excluded', False), ('steps', 100000)):
        corrupt = deepcopy(state); corrupt[key] = replacement
        check('reject corrupt '+key, not cover.verify_cover(*args, corrupt))
    corrupt = deepcopy(state); corrupt['nodes']['']['split']['midpoint'] += F(1, 100)
    check('reject gapped split midpoint', not cover.verify_cover(*args, corrupt))
    corrupt = deepcopy(a); corrupt['events'][0]['result']['output_intervals']['beta'] = (F(10), F(10))
    check('reject corrupted arithmetic enclosure', not cover.verify_cover(*args, corrupt))
    changed = list(args); changed[3] = (F(1),)
    check('resume binds targets', not cover.verify_cover(*changed, state))
    changed = list(args); changed[4] = (F(1),)
    check('resume binds allowances', not cover.verify_cover(*changed, state))
    changed = list(args); changed[1] = {'x': (F(-2), F(1))}
    check('resume binds initial box', not cover.verify_cover(*changed, state))
    changed = list(args); changed[5] = Z[:3]+((F(-4), F(5)),)
    check('resume binds complete affine prior', not cover.verify_cover(*changed, state))
    changed = list(args); changed[2] = (('zero', ('zero',)*4),)
    check('resume binds row mapping', not cover.verify_cover(*changed, state))
    check('resume binds threshold', not cover.verify_cover(*args, state, profile_threshold=F(1, 10)))
    check('resume binds settings', not cover.verify_cover(*args, state, settings={'bits': 80}))
    check('resume binds source declaration tag', not cover.verify_cover(*args, state, source_tag='foreign'))
    changed = list(args); changed[0] = make(lambda b, x: x-x+2)[0]
    check('resume binds DAG', not cover.verify_cover(*changed, state))

    # Closed threshold equality survives at q=0, in every boundary-containing child.
    boundary_args = make(lambda b, x: x, {'x': (F(0), F(1))})
    boundary = execute(boundary_args, 28)
    check('threshold equality never excluded', not boundary['all_cells_excluded'])
    check('zero boundary present in pending cover', any(boundary['nodes'][p]['box']['x'][0] == 0 for p in boundary['pending']))
    check('boundary cover still partitions root', partition_check(boundary))
    check('strictly positive remote cells are excluded', boundary['excluded_count'] > 0)

    # Fourteen original inputs retained, eleven singleton coordinates never split.
    b = arithmetic.ExpressionBuilder(); variables = [b.input('q'+str(i)) for i in range(14)]
    dag = b.freeze({'zero': b.constant(0)})
    box = {'q'+str(i): ((F(-i), F(i+1)) if i < 3 else (F(i), F(i))) for i in range(14)}
    args14 = (dag, box, (('zero', ('zero',)*4),), (0,), (0,), Z)
    s14 = execute(args14, 50)
    check('all fourteen coordinates retained in every cell', all(len(n['box']) == 14 for n in s14['nodes'].values()))
    check('singleton coordinates never split', all(n['split']['coordinate'] in ('q0', 'q1', 'q2') for n in s14['nodes'].values() if n['split']))
    check('normalized tie order cycles through positive-width coordinates',
          [s14['nodes'][p]['split']['coordinate'] for p in ('', '0', '00')] == ['q0', 'q1', 'q2'])
    check('14D closed partition independent check', partition_check(s14))

    # Resource retries grow from zero without causing geometric subdivision.
    resource = execute(make(lambda b, x: b.constant(2)), 30,
                       settings={'max_nodes': 0, 'max_operations': 0, 'max_rational_bits': 1})
    check('zero arithmetic caps eventually admit finite DAG', resource['all_cells_excluded'])
    check('resource failure retries same cell', resource['split_count'] == 0)
    check('resource stages increase beyond depth', max(e['result']['settings']['bits'] for e in resource['events'] if e['phase']=='arithmetic') > 64)

    # Frozen coefficient problem is reused across capped LP attempts.
    b = arithmetic.ExpressionBuilder(); b.input('x'); one=b.constant(1); zero=b.constant(0)
    dag=b.freeze({'a':one,'z':zero,'b0':b.constant(-125),'b1':b.constant(-127)})
    lp_args=(dag, {'x': (0, 0)}, (('b0',('a','z','z','z')),('b1',('a','z','z','z'))), (0,0),(0,0),Z)
    lp_settings={'max_total_pivots':0,'max_rows':0,'max_sign_branches':0,'lp_max_rational_bits':1}
    frozen=execute(lp_args, 28, settings=lp_settings)
    lp_events=[e for e in frozen['events'] if e['phase']=='lp']
    check('all LP caps grow from zero to verified exclusion', frozen['all_cells_excluded'])
    check('LP retries retain one exact problem', len({e['result']['problem_fingerprint'] for e in lp_events}) == 1 and len(lp_events)>1)
    check('no arithmetic reevaluation during capped frozen LP retries', [e['phase'] for e in frozen['events'][:4]] == ['arithmetic','lp','lp','lp'])

    # Singleton numerical precision grows independently of depth.
    tiny_args=make(lambda b,x: b.constant(F(1,1<<90)).reciprocal(), {'x': (0,0)})
    tiny=execute(tiny_args, 12)
    check('singleton tiny denominator resolves at increased precision', tiny['all_cells_excluded'])
    check('singleton precision refinement does not invent children', tiny['split_count'] == 0)
    check('exact zero root is valid', execute(make(lambda b,x:x.square().sqrt()+1, {'x':(0,0)}), 3)['all_cells_excluded'])

    # Undefined zero-denominator boundaries stay covered; other cells get FIFO service.
    domain_args=make(lambda b,x:x.reciprocal())
    domain=execute(domain_args, 24)
    check('undefined critical boundary survives', not domain['all_cells_excluded'])
    check('both sides of denominator boundary are serviced', any(e['path'].startswith('0') for e in domain['events']) and any(e['path'].startswith('1') for e in domain['events']))
    check('undefined boundary partition remains exact', partition_check(domain))
    check('domain failures did not starve remote exclusion', domain['excluded_count'] > 0)

    # Exceptions/forged proposals cannot destroy the caller's saved state.
    exception_args=make(lambda b,x:b.constant(2))
    begin=cover.start_cover(*exception_args)
    with patch.object(arithmetic,'evaluate_dag',side_effect=RuntimeError('deliberate abstract failure')):
        failed=cover.advance_cover(*exception_args,begin,max_steps=1)
    check('external failure retains unresolved parent', failed['pending'] == ('',) and failed['nodes']['']['precision_round'] == 1)
    check('failure event replays without claiming a result', cover.verify_cover(*exception_args,failed))
    check('caller state was not mutated', begin == cover.start_cover(*exception_args))
    recovered=cover.advance_cover(*exception_args,failed,max_steps=3)
    check('retained failure resumes to strict exclusion', recovered['all_cells_excluded'])
    bad=deepcopy(lp_events[-1]['result']); bad['lower_bound']=F(1000)
    with patch.object(cover.fiber,'profile_interval_fiber',return_value=bad):
        rejected=cover.advance_cover(*lp_args,cover.start_cover(*lp_args),max_steps=2)
    check('corrupt LP proposal retained as unresolved', rejected['pending'] == ('',) and rejected['events'][-1]['failure'] is not None)
    check('corrupt proposal failure history replays', cover.verify_cover(*lp_args,rejected))

    # Optional bounded v6 gate preserves shared nonlinear atoms on a whole cell.
    b=arithmetic.ExpressionBuilder(); x=b.input('x'); u=(1+x.square()).sqrt(); zero=b.constant(0)
    mu=(F(125),F(17,2),F(0),F(0)); outputs={'zero':zero}; row_outputs=[]
    for i in range(5):
        beta=-(mu[i]+u) if i<4 else -(u*sum(mu)+4*u.square()+1)
        outputs['b'+str(i)]=beta; columns=[]
        for j in range(4):
            name='a'+str(i)+'_'+str(j); outputs[name]=b.constant(int(i==j)) if i<4 else u
            columns.append(name)
        row_outputs.append(('b'+str(i),tuple(columns)))
    ca=(b.freeze(outputs),{'x':(-1,1)},tuple(row_outputs),(0,)*5,(0,)*5,Z)
    correlated=execute(ca, 2, settings={'cofactor_settings':{}})
    check('whole-cell correlated cofactor gate excludes root', correlated['all_cells_excluded'] and correlated['nodes']['']['exclusion']['kind']=='cofactor')
    decoded=cover.decode_checkpoint(cover.encode_checkpoint(correlated))
    check('compiled cofactor DAG survives exact checkpoint transport', decoded == correlated and cover.verify_cover(*ca,decoded,settings={'cofactor_settings':{}}))
    fallback=execute(exception_args, 5, settings={'cofactor_settings':{'max_nodes':0}})
    check('bounded cofactor failure reaches mandatory direct fallback', fallback['all_cells_excluded'] and any(e['phase']=='arithmetic' for e in fallback['events']))

    # Optical allowances and a profile threshold are added only on data rows.
    b=arithmetic.ExpressionBuilder(); b.input('x')
    dag=b.freeze({'z':b.constant(0),'one':b.constant(1)})
    tolerance_args=(dag,{'x':(0,0)},(('z',('one','z','z','z')),),(202,),(1,),Z)
    equality=execute(tolerance_args,5,profile_threshold=1,settings={'cofactor_settings':{}})
    check('allowance plus threshold equality survives at native prior endpoint', not equality['all_cells_excluded'] and equality['context']['affine_box'] == Z)
    strict=execute(tolerance_args,5,profile_threshold=0,settings={'cofactor_settings':{}})
    check('same exact data excludes at smaller tolerance', strict['all_cells_excluded'])

    # Reject invalid context instead of silently changing a prior or threshold.
    for label, action in (
        ('negative threshold', lambda:cover.start_cover(*args,profile_threshold=-1)),
        ('boolean work limit', lambda:cover.advance_cover(*args,initial,max_steps=True)),
        ('unknown setting', lambda:cover.start_cover(*args,settings={'unknown':1})),
        ('nonpositive precision growth', lambda:cover.start_cover(*args,settings={'precision_increment':0})),
        ('duplicate checkpoint key',lambda:cover.decode_checkpoint('["dict",[["x",["scalar",1]],["x",["scalar",2]]]]'))):
        try: action()
        except (ValueError,TypeError): check('reject '+label,True)
        else: check('reject '+label,False)

    paths=[Path(__file__), ROOT/'risley_lattice/profiled_cover_2026_09_27.py',
           ROOT/'paper/PROFILED_COVER_2026_09_27.md']
    paths += [ROOT/'risley_lattice'/name for name in (
        'center_expression_arithmetic_2026_09_27.py','affine_fiber_profile_2026_09_27.py',
        'profile_accuracy_bridge_2026_09_27.py','cofactor_cell_pipeline_2026_09_27.py')]
    report=dict(passed=True,check_count=len(CHECKS),checks=CHECKS,
        positive_gap_cover_steps=state['steps'],positive_gap_excluded_leaves=state['excluded_count'],
        singleton_precision_bits=[e['result']['settings']['bits'] for e in tiny['events'] if e['phase']=='arithmetic'],
        zero_cap_frozen_lp_attempts=len(lp_events),
        source_hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        optical_dag_evaluations=0,optical_records=0,optical_forward_calls=0,
        scope='Abstract generic expression cells, exact split union and replay; no physical inverse outcome.')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('passed','check_count','positive_gap_cover_steps','positive_gap_excluded_leaves','zero_cap_frozen_lp_attempts')}))


if __name__=='__main__': main()
