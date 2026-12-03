"""Independent generic composition audit; no optical operations or values."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import coupled_profile_transport_v20_2026_09_27 as k
from risley_lattice import coupled_rotor_profile_v20_2026_09_27 as profile
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic


def compose(*,varying=False,domain_guard=None):
    p=profile.coupled_profile_problem(('x0','x1','y0','y1'),((0,0),(1,0),(0,1),(1,1)),
        ((1,-1,2),(2,1,-1),(-1,2,1),(1,1,1)),((1,1,1),)*4,((2,2,2),)*4,(3,-2,2,-1),
        distance_interval=(2,3),amplitude_intervals=((1,2),(F(1,2),1),(0,F(1,4))),sample_count=2,axis_rms=(F(1,4),F(1,2)))
    requested={'row:x0:upper':1,'row:x1:lower':1,'row:y0:upper':2,'row:y1:lower':2}
    alpha=tuple(F(requested.get(row['id'],0)) for row in p['inequalities'])
    b=arithmetic.ExpressionBuilder();q=b.input('q');outputs={};rows=[]
    if domain_guard=='root':outputs['unused_domain']=0*(q-3).sqrt()
    if domain_guard=='reciprocal':outputs['unused_domain']=0/q
    for i,row in enumerate(p['inequalities']):
        names=tuple(f'C:{i}:{j}' for j in range(4));rhs=f'b:{i}'
        for name,value in zip(names,row['product_coefficients']):outputs[name]=b.constant(value)
        outputs[rhs]=q.square() if varying and i==0 else b.constant(row['rhs'])
        rows.append(dict(row_coefficients=row['row_coefficients'],baseline_coefficients=row['baseline_coefficients'],product_outputs=names,rhs_output=rhs))
    dag=b.freeze(outputs)
    context=dict(row_ids=p['row_ids'],row_axes=tuple(a for _,a in p['row_keys']),inequalities=tuple(rows),multipliers=alpha,
        distance_interval=p['distance_interval'],amplitude_intervals=p['amplitude_intervals'],values=p['values'],sample_count=p['sample_count'],axis_rms=p['axis_rms'])
    return p,dag,context


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    def refused(call):
        try:out=call();return type(out) is dict and out.get('status')=='unresolved'
        except (ValueError,TypeError,KeyError,ArithmeticError):return True
    p,dag,ctx=compose();box={'q':(-1,1)}
    direct=profile.certify_coupled_dual(p,ctx['multipliers'])
    proof=k.certify_profile_transport(dag,box,**ctx)
    check('all actual generic inequality blocks translated without omission',len(ctx['inequalities'])==len(p['inequalities'])==8)
    check('independent combined product coefficient',direct['product_coefficients']==(0,4,-4,-8))
    check('independent same-distance support and row pairing',direct['support_upper']==6 and direct['data_pairing']==11)
    check('constant-output composition exactly matches fixed-feature support',proof['support_upper']==direct['support_upper'])
    check('constant-output composition exactly matches combined row functional',proof['program']['context']['row_weights']==direct['row_weights']==(1,-1,2,-2))
    check('constant-output composition preserves both original noise budgets',proof['noise_squared']==direct['separate_axis_noise_squared']==(F(1,4),4))
    check('constant-output composition preserves strict verdict',proof['excluded']==direct['relaxation_excluded']==True)
    check('all sixteen corners are retained with original domain prefix',len(proof['corner_upper_bounds'])==16 and proof['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)
    check('actual context reconstructs verified transport',k.verify_profile_transport(dag,box,proof,**ctx))
    vertices=tuple((d,d*a,d*b,d*c) for d,a,b,c in product((2,3),(1,2),(F(1,2),1),(0,F(1,4))))
    expected=tuple(-4*a+4*b+8*c for _,a,b,c in vertices)
    check('every constant corner independently computed',proof['corner_upper_bounds']==expected)
    pv,dv,cv=compose(varying=True)
    tight=k.certify_profile_transport(dv,{'q':(-1,1)},**cv)
    wide=k.certify_profile_transport(dv,{'q':(-2,2)},**cv)
    check('whole quadratic cell retains useful exact upper',tight['support_upper']==7 and tight['excluded'])
    check('larger quadratic cell safely retains possible fit',wide['support_upper']==10 and not wide['excluded'])
    check('all nonlinear corner enclosures share same quadratic variation',tight['corner_upper_bounds']==tuple(v+1 for v in expected))
    comparisons=0
    for q,vertex in product(tuple(F(i,2) for i in range(-4,5)),vertices):
        exact=q*q-4*vertex[1]+4*vertex[2]+8*vertex[3]
        assert exact<=wide['support_upper'];comparisons+=1
    check('144 independently expanded whole-family corner comparisons',comparisons==144)
    check('narrow proof cannot be reused on wider input box',not k.verify_profile_transport(dv,{'q':(-2,2)},tight,**cv))
    # Original domains cannot disappear behind zero coefficients.
    for guard,input_box in (('root',{'q':(-1,1)}),('reciprocal',{'q':(0,0)})):
        _,bad,context=compose(domain_guard=guard)
        got=k.certify_profile_transport(bad,input_box,**context)
        check('zero-multiplied '+guard+' retains original domain failure',got['status']=='unresolved' and not got['excluded'])
    for key,value in (('max_nodes',0),('max_operations',0),('max_rational_bits',1)):
        got=k.certify_profile_transport(dag,box,**ctx,**{key:value})
        check(key+' refuses incomplete whole-cell proof',got['status']=='unresolved' and not got['excluded'])
    zero=k.certify_profile_transport(dag,box,**{**ctx,'multipliers':(0,)*8})
    check('zero dual preserves boundary without exclusion',zero['support_upper']==0 and zero['gap']==0 and not zero['excluded'])
    singleton=k.certify_profile_transport(dag,box,**{**ctx,'distance_interval':(2,2),'amplitude_intervals':((1,1),(1,1),(0,0))})
    check('degenerate product hull still carries complete corners',len(singleton['corner_upper_bounds'])==16 and len(set(singleton['corner_upper_bounds']))==1)
    unbalanced=list(ctx['multipliers']);unbalanced[0]+=F(1,10**20)
    check('arbitrarily small unbounded residual is refused',refused(lambda:k.certify_profile_transport(dag,box,**{**ctx,'multipliers':unbalanced})))
    negative=list(ctx['multipliers']);negative[0]=-1
    check('negative inequality multiplier refused',refused(lambda:k.certify_profile_transport(dag,box,**{**ctx,'multipliers':negative})))
    for key,value in (('support_upper',F(-10)),('excluded',1),('actual_source_binding_verified',True),('corner_upper_bounds',proof['corner_upper_bounds'][:-1])):
        forged=deepcopy(proof);forged[key]=value
        check('typed replay rejects corruption '+key,not k.verify_profile_transport(dag,box,forged,**ctx))
    for field in ('values','row_ids','row_axes','distance','amplitudes','gain','rhs','noise','count'):
        changed=deepcopy(ctx)
        if field=='values':changed['values']=(4,)+ctx['values'][1:]
        elif field=='row_ids':changed['row_ids']=('foreign',)+ctx['row_ids'][1:]
        elif field=='row_axes':changed['row_axes']=(1,0,0,1)
        elif field=='distance':changed['distance_interval']=(1,3)
        elif field=='amplitudes':changed['amplitude_intervals']=((0,2),)+ctx['amplitude_intervals'][1:]
        elif field=='gain':
            rows=list(changed['inequalities']);rows[0]['product_outputs']=('C:1:1',)+rows[0]['product_outputs'][1:];changed['inequalities']=tuple(rows)
        elif field=='rhs':
            rows=list(changed['inequalities']);rows[0]['rhs_output']='C:0:1';changed['inequalities']=tuple(rows)
        elif field=='noise':changed['axis_rms']=(F(1,3),F(1,2))
        else:changed['sample_count']=3
        check('fresh replay binds actual '+field,not k.verify_profile_transport(dag,box,proof,**changed))
    check('source prefix mutation refuses old proof',not k.verify_profile_transport(dv,box,proof,**ctx))
    bad=deepcopy(ctx);bad['inequalities'][0]['unproved_optical_scope']=True
    check('unknown inequality metadata refused',refused(lambda:k.certify_profile_transport(dag,box,**bad)))
    check('no generic replay creates physical provenance',proof['actual_source_binding_verified'] is False and proof['caller_inequality_provenance_verified'] is False and proof['actual_optical_exclusion_proved'] is False)
    paths=('risley_lattice/coupled_profile_transport_v20_2026_09_27.py','paper/COUPLED_PROFILE_TRANSPORT_V20_2026_09_27.md',
        'experiments/coupled_profile_transport_v20_2026_09_27.py','experiments/results/universal_attack_2026_09_27/coupled_profile_transport_v20.json',
        'paper/COUPLED_PROFILE_TRANSPORT_INDEPENDENT_AUDIT_V20_2026_09_27.md','experiments/coupled_profile_transport_independent_audit_v20_2026_09_27.py',
        'risley_lattice/coupled_rotor_profile_v20_2026_09_27.py','paper/COUPLED_ROTOR_PROFILE_V20_2026_09_27.md',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py','risley_lattice/rotor_product_support_v19_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        independent_expanded_corner_comparisons=comparisons,fixed_profile_direct_composition_verified=True,whole_nonlinear_widening_retained=True,
        no_defect_found=True,source_binding_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        physical_rotor_evaluations=0,observations_instantiated=0)
    target=ROOT/'experiments/results/universal_attack_2026_09_27/coupled_profile_transport_independent_audit_v20.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','check_count','independent_expanded_corner_comparisons')}))


if __name__=='__main__':main()
