"""Exact algebra/LP controls for shared-factor minors; no optical solve."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.polynomial_lp import build_relaxation
from risley_lattice.poly_dual import verify_bound, exact_rational
from risley_lattice.shared_factor_minors import (
    add_shared_factor_minors, verify_shared_factor_minors, extend_genuine_lift, lp_fingerprint)


def graph(names,equalities):
    return SimpleNamespace(variable_names=list(names),
        equalities=[Constraint('eq_'+str(i),poly,'eq') for i,poly in enumerate(equalities)],
        inequalities=[])


def feasible(lp,values):
    values = list(map(F,values))
    if len(values) != len(lp.names):
        return False
    def dot(row):
        return sum((F(c)*values[i] for i,c in row.items()),F(0))
    return (all(F(lo)<=v<=F(hi) for v,(lo,hi) in zip(values,lp.bounds))
        and all(dot(row)==F(rhs) for row,rhs in zip(lp.eq_rows,lp.eq_rhs))
        and all(dot(row)<=F(rhs) for row,rhs in zip(lp.ub_rows,lp.ub_rhs)))


def main():
    checks = {}
    def check(name,condition):
        assert condition,name
        checks[name]=True
    def rejected(name,call):
        try:
            call()
        except (ValueError,TypeError,KeyError):
            checks[name]=True
        else:
            raise AssertionError(name)
    with patch('subprocess.Popen',side_effect=AssertionError('No worker allowed')):
        u,v,w,p,q = [P.variable(i) for i in range(5)]
        base=build_relaxation(graph(('u','v','w','p','q'),(p-u*v,q-u*w)),[(-1,1)]*5)
        untouched=deepcopy(base)
        extended=deepcopy(base)
        proof=add_shared_factor_minors(extended,factors=[0])
        check('one_shared_factor_minor',proof['added_equalities']==1 and proof['added_variables']==2)
        check('original_lp_retained',extended.eq_rows[:len(base.eq_rows)]==base.eq_rows
            and extended.ub_rows[:len(base.ub_rows)]==base.ub_rows
            and extended.products==base.products and extended.centers==base.centers
            and extended.scales==base.scales)
        check('independent_base_unchanged',lp_fingerprint(base)==lp_fingerprint(untouched))
        check('exact_replay',verify_shared_factor_minors(base,extended,proof)['verified'])
        witness_count=0
        for x,y,z in product((F(-1),F(-1,2),F(0),F(1,3),F(1)),repeat=3):
            lifted=base.normalized_witness((x,y,z,x*y,x*z))
            assert feasible(base,lifted)
            assert feasible(extended,extend_genuine_lift(lifted,proof))
            witness_count+=1
        check('all125_exact_rank_one_lifts_preserved',witness_count==125)
        check('zero_factor_allowed',feasible(extended,extend_genuine_lift(
            base.normalized_witness((0,F(1,3),F(-1,2),0,0)),proof)))

        # Genuine strict strengthening. Exact source equalities set u^2=1
        # and uv=0. Their lifted columns therefore have justified fixed bounds.
        # At u=0,v=1/2 the base McCormick relaxation is feasible, even though
        # no physical polynomial solution has v!=0. The new minor gives
        # (u^2)*v=(uv)*u, hence v=0, without division by u.
        u,v = P.variable(0),P.variable(1)
        weak=build_relaxation(graph(('u','v'),(u*u-1,u*v)),[(-1,1)]*2)
        square_col=weak.products[(0,0)]; mixed_col=weak.products[(0,1)]
        weak.bounds[square_col]=(F(1),F(1))
        weak.bounds[mixed_col]=(F(0),F(0))
        false=[F(0),F(1,2)]+[F(0)]*(len(weak.names)-2)
        false[square_col]=1;false[mixed_col]=0
        check('base_admits_strict_false_point',feasible(weak,false))
        strong=deepcopy(weak)
        strong_proof=add_shared_factor_minors(strong,factors=[0])
        minor=strong_proof['minor_equalities'][0]
        pw,qv=minor['second_product_columns']
        definition=next(d for d in strong_proof['second_layer_products'] if d['column']==pw)
        lower_envelope,upper_envelope=definition['envelope_rows'][0],definition['envelope_rows'][2]
        eq=[F(0)]*len(strong.eq_rows);eq[minor['equality_row']]=1
        upper_weights=[F(0)]*len(strong.ub_rows);upper_weights[lower_envelope]=1
        lower_weights=[F(0)]*len(strong.ub_rows);lower_weights[upper_envelope]=1
        upper=verify_bound({1:1},strong.eq_rows,strong.eq_rhs,strong.ub_rows,strong.ub_rhs,
            strong.bounds,eq,upper_weights,sense='upper',include_witness=False)
        lower=verify_bound({1:1},strong.eq_rows,strong.eq_rhs,strong.ub_rows,strong.ub_rhs,
            strong.bounds,eq,lower_weights,sense='lower',include_witness=False)
        check('strict_strengthening_upper_v_zero',exact_rational(upper['exact_bound'])==0)
        check('strict_strengthening_lower_v_zero',exact_rational(lower['exact_bound'])==0)
        check('false_point_cannot_extend',false[1]>exact_rational(upper['exact_bound']))
        for sign in (-1,1):
            exact=weak.normalized_witness((sign,0))
            check('strict_example_true_'+str(sign),feasible(strong,extend_genuine_lift(exact,strong_proof)))

        # The same quadratic second-layer product is shared across stars.
        x=[P.variable(i) for i in range(6)]
        triangle=build_relaxation(graph(tuple('abcdef'),
            (x[3]-x[0]*x[1],x[4]-x[0]*x[2],x[5]-x[1]*x[2])),[(-1,1)]*6)
        triangle_proof=add_shared_factor_minors(triangle,factors=[0,1,2])
        check('canonical_second_layer_product_reuse',triangle_proof['added_equalities']==3
            and triangle_proof['added_variables']==3)
        capped=deepcopy(base)
        cp=add_shared_factor_minors(capped,factors=[0],max_new_rows=0)
        check('zero_cap_no_mutation',cp['capped'] and lp_fingerprint(capped)==lp_fingerprint(base))
        absent=deepcopy(base)
        ap=add_shared_factor_minors(absent,factors=[4])
        check('nonfactor_does_not_invent_definition',ap['added_equalities']==0)
        renamed=deepcopy(base);renamed.names=[f'opaque_{i}' for i in range(len(base.names))]
        rp=add_shared_factor_minors(renamed,factors=[0])
        check('names_do_not_determine_semantics',rp['minor_equalities']==proof['minor_equalities'])
        for kwargs in ({'factors':[True]}, {'factors':[0,0]}, {'factors':[99]},
                       {'anchors_per_factor':0},{'anchors_per_factor':True},{'max_new_rows':-1}):
            fresh=deepcopy(base)
            rejected('invalid_'+str(kwargs),lambda kwargs=kwargs,fresh=fresh:
                add_shared_factor_minors(fresh,**kwargs))
            assert lp_fingerprint(fresh)==lp_fingerprint(base)
        rejected('repeated_closure_rejected',lambda:add_shared_factor_minors(extended,factors=[0]))
        for field in ('base_lp_sha256','source_sha256','extended_lp_sha256'):
            changed=deepcopy(proof);changed[field]='0'*64
            rejected('tamper_'+field,lambda changed=changed:
                verify_shared_factor_minors(base,extended,changed))
        changed=deepcopy(proof);changed['minor_equalities'][0]['partners'].reverse()
        rejected('tamper_product_provenance',lambda:verify_shared_factor_minors(base,extended,changed))
        changed_lp=deepcopy(extended);changed_lp.eq_rhs[-1]=1
        rejected('tamper_added_row',lambda:verify_shared_factor_minors(base,changed_lp,proof))
        changed_base=deepcopy(base);changed_base.ub_rhs[0]+=1
        rejected('tamper_base_inequality',lambda:verify_shared_factor_minors(changed_base,extended,proof))
        check('no_physical_or_recovery_promotion',not proof['physical_feasibility_or_recovery_proved']
            and not proof['prior_or_optical_outer_model_authenticated'] and proof['solver_calls']==0)
    result=dict(status='PASS',check_count=len(checks),checks=checks,
        exact_rank_one_controls=witness_count,strict_strengthening=dict(
            base_false_point=list(map(str,false)),proved_v_lower='0',proved_v_upper='0',
            exact_dual_upper=upper,exact_dual_lower=lower),
        optical_cases=0,optimizer_calls=0,solver_calls=0,
        source_sha256=proof['source_sha256'],
        test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with Path(sys.argv[1]).open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),rank_one_controls=witness_count,
                         strict_improvement=True,solver_calls=0)))


if __name__=='__main__':main()
