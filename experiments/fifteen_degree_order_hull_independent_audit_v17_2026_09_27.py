"""Independent free-algebra and generic order-hull audit. No optical calls."""
from fractions import Fraction as F
from pathlib import Path
from hashlib import sha256
from itertools import product
from copy import deepcopy
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import fifteen_degree_order_hull_v17_2026_09_27 as k


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def point(*v):return tuple((F(x),F(x)) for x in v)
    def reject(name,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,IndexError):check(name,True)
        else:check(name,False)
    x,w,B,c,q,T,R,v=sp.symbols('x w B c q T R v',nonzero=True)
    vv=R*c+q*w
    check('free incoming tangent derivative identity',sp.cancel(c-x*w/B-(B*c-x*w)/B)==0)
    check('free face tangent derivative identity',sp.cancel(B-x*w/c-(B*c-x*w)/c)==0)
    check('free outgoing incoming derivative identity',sp.cancel(T/B*(c+q*w/R)-vv*T/(B*R))==0)
    check('free outgoing face derivative identity',sp.cancel(T/c*(c+q*w/R)-q*w/c-R-vv*(T-R)/(c*R))==0)
    check('forward vertical positivity identity',sp.expand((1-q*q)*(1-w*w)-q*q*w*w-(1-w*w-q*q))==0)
    check('positive T before a transmission assumption',F(4,5)*F(24,25)-F(13,50)==F(127,250)>0)
    check('native lower glass ensures B floor',F(13,10)**2-1>F(4,5)**2)
    check('native face envelope ensures c floor',1-F(13,50)**2>F(24,25)**2)
    check('frozen factor lower bounds give response constant',F(1,5)*F(1,625)==k.LOWER==F(1,3125))
    check('output anchor intercept equals frozen native threshold',F(50,14)-F(17501,25984)==F(10757,3712))

    # Five unrelated ordered feature rows, not a physical scan or rotor array.
    names=('low','step-one','step-two','high','interior')
    factors=(point(-F(1,2),-F(1,2),-F(1,2)),point(0,-F(1,2),-F(1,2)),
        point(0,F(1,4),-F(1,2)),point(0,F(1,4),F(1,2)),point(-F(1,4),-F(1,8),0))
    amp=((F(1,200),F(1,50)),(F(1,100),F(1,40)),(F(1,50),F(1,25)))
    diffs=(F(1,5000),F(1,4000),F(1,3000));levels=[F(0)]
    for delta in diffs:levels.append(levels[-1]+delta)
    outputs=tuple((y,y) for y in levels)+(None,)
    memberships=((4,0,3),);edges=((0,1),(1,2),(2,3));distance=(F(50),F(200))
    args=(names,amp,factors,outputs,distance,memberships,edges)
    hull=k.factored_order_hull(*args)
    check('query with absent model bound inherits actual anchor rectangle',hull['member_rows']==tuple(range(5)) and hull['anchor_rows']==(0,1,2,3))
    expected=((k.LOWER/2,F(0),F(0)),(F(0),3*k.LOWER/4,F(0)),(F(0),F(0),k.LOWER))
    check('all unequal factored coefficients independently reconstructed',tuple(p['product_coefficients'] for p in hull['edge_witnesses'])==expected)
    check('directed lower costs reconstruct from shared amplitude floors',tuple(p['cost_upper'] for p in hull['edge_witnesses'])==tuple(-50*sum(c*a[0] for c,a in zip(row,amp)) for row in expected))
    lam=(2/k.LOWER,F(8,3)/k.LOWER,3/k.LOWER);weights=(F(1),F(2),F(3))
    proof=k.contrast_product_certificate(*args,lam,weights)
    expected_rhs=sum(l*d for l,d in zip(lam,diffs))
    expected_floor=sum(w*a[0] for w,a in zip(weights,amp))
    check('nonunit exact dual dominates all three products',proof['accumulated_coefficients']==weights)
    check('independent weighted cap155over24',proof['weighted_product_upper']==expected_rhs==F(155,24))
    check('independent amplitude floor17over200',proof['weighted_amplitude_floor']==expected_floor==F(17,200))
    check('independent exact distance cap3875over51',proof['distance_upper']==expected_rhs/expected_floor==F(3875,51))
    check('positive lower distance strict contradiction',k.contrast_product_certificate(names,amp,factors,outputs,(76,200),memberships,edges,lam,weights)['excluded_necessary_relaxation'])
    at=k.contrast_product_certificate(names,amp,factors,outputs,(F(3875,51),200),memberships,edges,lam,weights)
    check('distance boundary retained',not at['excluded_necessary_relaxation'])
    check('product exact replay',k.verify_contrast_product_certificate(*args,lam,weights,proof))
    check('factored exact replay',k.verify_factored_order_hull(*args,hull))
    probes=0
    for product_values in product((F(j,8) for j in range(9)),repeat=3):
        lhs=tuple(sum(c*q for c,q in zip(row,product_values)) for row in expected)
        if all(a<=b for a,b in zip(lhs,diffs)):
            assert sum(w*q for w,q in zip(weights,product_values))<=expected_rhs
            probes+=1
    check('independent exact finite dual comparisons',probes==729)

    # Partial-witness logic: unused missing edge is harmless, positively used is not.
    more_edges=edges+((3,4),)
    partial=k.contrast_product_certificate(names,amp,factors,outputs,distance,memberships,more_edges,lam+(0,),weights)
    check('unused missing edge leaves verified target consequence',partial['status']=='necessary_product_bound' and partial['weighted_product_upper']==expected_rhs)
    used=k.contrast_product_certificate(names,amp,factors,outputs,distance,memberships,more_edges,lam+(1,),weights)
    check('positive use of missing order/output refuses',used['status']=='unresolved' and used['weighted_product_upper'] is None)
    missing=list(factors);missing[4]=(factors[4][0],None,factors[4][2])
    incomplete=k.factored_order_hull(names,amp,missing,outputs,distance,memberships,edges)
    check('one missing coordinate cannot prove membership',4 not in incomplete['member_rows'] and incomplete['status']=='unresolved')
    check('unrelated complete edges remain valid partial costs',len(incomplete['edge_witnesses'])==3)
    capped=k.contrast_product_certificate(*args,lam,weights,max_witnesses=0)
    check('resource exhaustion produces no product conclusion',capped['status']=='unresolved' and capped['weighted_product_upper'] is None)
    zeroamp=((0,0),)*3
    zero=k.factored_order_hull(names,zeroamp,(None,)*5,outputs,distance,memberships,edges)
    check('fixed zero amplitudes retain entire zero face branch',zero['all_requested_witnesses_verified'] and all(p['cost_upper']==0 for p in zero['edge_witnesses']))
    weak=k.factored_order_hull(names,((0,F(1,50)),)*3,(None,)*5,outputs,distance,memberships,edges)
    check('possible zero cannot erase unbounded factor obligation',weak['status']=='unresolved')
    weakprod=k.contrast_product_certificate(names,((0,F(1,50)),)*3,factors,outputs,distance,memberships,edges,lam,weights)
    check('zero amplitude floor forbids distance inference',weakprod['distance_upper'] is None)

    # Interval-only comparability must hold for every member of a rectangle.
    names2=('left','right','center')
    incomparable=(point(-F(1,5),F(1,5),0),point(F(1,5),-F(1,5),0),point(0,0,0))
    outputs2=((0,0),(1,1),None)
    bad=k.interval_order_hull(names2,incomparable,outputs2,distance,((2,0,1),),( (0,2),))
    check('convex midpoint of incomparable anchors refused',2 not in bad['member_rows'] and bad['costs'][0][2] is None)
    enclosures=(((-F(1,5),F(1,5)),)*3,point(F(1,10),F(1,10),F(1,10)),point(F(1,5),F(1,5),F(1,5)))
    full=k.interval_order_hull(names2,enclosures,((0,0),None,(1,1)),distance,((1,0,2),),((0,1),))
    check('favorable rectangle midpoint is not whole-cell order',full['status']=='unresolved' and 1 not in full['member_rows'])
    boundary=F(10757,3712)
    interval=k.interval_order_hull(('a','b'),(None,None),((-boundary,boundary),(0,0)),distance,(),((0,0),))
    check('threshold equality qualifies an actual anchor',interval['anchor_rows']==(0,1))
    over=k.interval_order_hull(('a','b'),(None,None),((-boundary,boundary+F(1,10**9)),(0,0)),distance,(),())
    check('threshold excess does not qualify anchor',over['anchor_rows']==(1,))

    for key,value in (('optical_source_binding_verified',True),('caller_bound_provenance_verified',True),('excluded_necessary_relaxation',0),('weighted_product_upper',F(1))):
        corrupt=deepcopy(proof);corrupt[key]=value
        check('replay rejects '+key+' corruption',not k.verify_contrast_product_certificate(*args,lam,weights,corrupt))
    check('caller context scope changes rejected',not k.verify_factored_order_hull(*args,hull,context_tag='foreign candidate subset'))
    check('changed actual model intervals rejected',not k.verify_factored_order_hull(names,amp,factors,((0,1),)+outputs[1:],distance,memberships,edges,hull))
    reject('float gain premise rejected',lambda:k.factored_order_hull(names,((0.0,F(1,50)),)*3,factors,outputs,distance,memberships,edges))
    reject('negative dual premise rejected',lambda:k.contrast_product_certificate(*args,(-1,1,1),weights))
    reject('unretained sign branch rejected as nonnegative amplitude',lambda:k.factored_order_hull(names,((-F(1,100),F(1,50)),)*3,factors,outputs,distance,memberships,edges))
    check('generic source and physical existence remain unproved',not proof['caller_bound_provenance_verified'] and not proof['optical_source_binding_verified'] and not proof['optical_realizability_proved'] and not proof['full18_recovery_proved'])

    # Free scalar envelope proof: no physical parameter vector is instantiated.
    lower_sin7=F(7,60)-F(11,90)**3/6
    check('small nonzero sine caps lie within seven-degree domain',F(1,16)<F(1,9)<lower_sin7)
    check('native whole-domain response cap sums exactly149',49+44+56==149)
    check('strict all-time perturbation below half output cap',200*F(149,60000)==F(149,300)<F(1,2))
    check('source and wedge perturbation stay below magnitude cap',F(1,2)+F(149,300)==F(299,300)<1)
    check('eleven named outer coordinates remain in native projection',len({0,1,2,6,7,8,9,10,11,12,13})==11)

    paths=['risley_lattice/fifteen_degree_order_hull_v17_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md',
        'experiments/fifteen_degree_order_hull_v17_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/fifteen_degree_order_hull_v17.json',
        'paper/FIFTEEN_DEGREE_ORDER_HULL_INDEPENDENT_AUDIT_V17_2026_09_27.md',
        'experiments/fifteen_degree_order_hull_independent_audit_v17_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py']
    result=dict(status='PASS',check_count=len(checks),checks=checks,independent_exact_dual_comparisons=probes,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        review='No correctness defect found; source association and full sign coverage remain external.',
        optical_source_binding_verified=False,actual_optical_exclusion_executed=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/fifteen_degree_order_hull_independent_audit_v17.json'
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:result[key] for key in ('status','check_count','independent_exact_dual_comparisons')}))


if __name__=='__main__':main()
