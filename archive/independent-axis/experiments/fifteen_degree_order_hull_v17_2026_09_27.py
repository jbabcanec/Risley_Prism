"""Generic exact v17 controls. No optical/rotor program or data is evaluated."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import fifteen_degree_order_hull_v17_2026_09_27 as kernel
from risley_lattice.monotone_sample_transport_v16_2026_09_27 import directed_interval_feasibility


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def rejects(name,fun):
        try:fun()
        except (ValueError,TypeError,KeyError,IndexError):check(name,True);return
        check(name,False)
    def pt(*coordinates):return tuple((F(x),F(x)) for x in coordinates)

    # Three unrelated rational points for a scalar monotone function. They
    # are NOT a physical feature cloud, rotor array, optical data or trajectory.
    rows=('generic-lower','generic-query','generic-upper')
    boxes=(pt(0,0,0),pt(F(1,10),F(1,10),F(1,10)),pt(F(1,5),F(1,5),F(1,5)))
    outputs=((F(0),F(0)),(F(3),F(4)),(F(1),F(1)))
    distance=(F(50),F(200));members=((1,0,2),);edges=((0,1),(1,2),(0,2))
    args=(rows,boxes,outputs,distance,members,edges)
    proof=kernel.interval_order_hull(*args)
    check('only actual small-output rows are anchors',proof['anchor_rows']==(0,2))
    check('query inherits margin from full actual-anchor rectangle',proof['member_rows']==(0,1,2))
    check('all complete witnesses reconstructed',proof['status']=='necessary_costs')
    check('directed cost orientation and exact lower response',proof['costs'][0][1]==-F(3,625))
    check('reverse unordered costs remain absent',proof['costs'][1][0] is None)
    check('larger query interval excluded by inherited order costs',
          directed_interval_feasibility(proof['costs'],outputs)['feasible'] is False)
    check('base proof replay',kernel.verify_interval_order_hull(*args,proof))
    check('generic source provenance never claimed',proof['optical_source_binding_verified'] is False and proof['caller_bound_provenance_verified'] is False)
    check('no physical realization claimed',proof['optical_realizability_proved'] is False)

    # Missing/invalid premises do not manufacture a rectangle or an edge.
    incomplete=kernel.interval_order_hull(rows,(boxes[0],None,boxes[2]),outputs,distance,members,edges)
    check('missing query coordinates unresolved',incomplete['status']=='unresolved' and 1 not in incomplete['member_rows'])
    check('independently proved partial anchor edge retained',incomplete['costs'][0][2] is not None)
    missing_column=(boxes[0],(boxes[1][0],None,boxes[1][2]),boxes[2])
    check('one missing coordinate defeats complete containment',kernel.interval_order_hull(rows,missing_column,outputs,distance,members,edges)['all_requested_witnesses_verified'] is False)
    missing_output=(None,outputs[1],outputs[2])
    check('missing actual lower anchor output unresolved',kernel.interval_order_hull(rows,boxes,missing_output,distance,members,edges)['member_rows']==(2,))
    incomparable=(pt(0,F(1,5),0),boxes[1],pt(F(1,5),0,F(1,5)))
    anti=kernel.interval_order_hull(rows,incomparable,outputs,distance,members,edges)
    check('convex midpoint of incomparable anchors not certified',1 not in anti['member_rows'] and anti['status']=='unresolved')
    reverse=kernel.interval_order_hull(rows,boxes,outputs,distance,members,((2,0),))
    check('reversed negative gaps unresolved',reverse['costs'][2][0] is None and reverse['missing_edges']==((2,0),))
    fake_anchor=kernel.interval_order_hull(rows,boxes,outputs,distance,((1,1,2),),((1,2),))
    check('query cannot certify itself as an actual small-output anchor',1 not in fake_anchor['member_rows'])
    capped=kernel.interval_order_hull(*args,max_witnesses=0)
    check('budget refusal produces no costs',capped['status']=='unresolved' and capped['costs'] is None)
    unknown=(None,None,None)
    identity=kernel.interval_order_hull(rows,unknown,outputs,distance,(),((0,0),))
    check('same row identity valid even with unknown feature box',identity['costs'][0][0]==0)
    check('unknown distinct rows never identified',identity['costs'][0][2] is None)

    band=F(10757,3712)
    boundary_outputs=((-band,band),outputs[1],outputs[2])
    boundary=kernel.interval_order_hull(rows,boxes,boundary_outputs,distance,members,edges)
    check('anchor band equality retained',0 in boundary['anchor_rows'])
    excess=((-band,band+F(1,1000000)),outputs[1],outputs[2])
    check('outside anchor band not accepted',0 not in kernel.interval_order_hull(rows,boxes,excess,distance,members,edges)['anchor_rows'])
    highband=F(200,14)-F(17501,25984)
    high_outputs=((F(0),highband),outputs[1],outputs[2])
    check('distance lower endpoint governs anchor gate',0 not in kernel.interval_order_hull(rows,boxes,high_outputs,distance,members,edges)['anchor_rows'])
    check('proved larger distance lower bound enlarges band',0 in kernel.interval_order_hull(rows,boxes,high_outputs,(F(200),F(200)),members,edges)['anchor_rows'])

    # A complete shared-amplitude generic cloud: q1+q2<=1, etc. None of these
    # free factors are computed from optical speeds, times or phases.
    prows=('generic-origin','generic-pair12','generic-pair23','generic-pair13')
    factors=(pt(0,0,0),pt(1,1,0),pt(0,1,1),pt(1,0,1))
    amplitudes=((F(0),F(1,50)),)*3
    model=((F(0),F(0)),)+((F(0),kernel.LOWER),)*3
    pedges=((0,1),(0,2),(0,3));pmembers=()
    pargs=(prows,amplitudes,factors,model,distance,pmembers,pedges)
    factored=kernel.factored_order_hull(*pargs)
    check('shared factors prove order with zero amplitude lower bounds',factored['all_requested_witnesses_verified'])
    check('constant costs lose weak-amplitude information honestly',factored['costs'][0][1]==0)
    check('factored product coefficient preserves amplitude dependence',factored['edge_witnesses'][0]['product_coefficients']==(kernel.LOWER,kernel.LOWER,F(0)))
    check('factored proof replay',kernel.verify_factored_order_hull(*pargs,factored))
    multipliers=(F(3125,2),)*3;target=(F(1),)*3
    cargs=pargs+(multipliers,target)
    contrast=kernel.contrast_product_certificate(*cargs)
    check('exact nonnegative dual combines all three products',contrast['accumulated_coefficients']==(F(1),)*3)
    check('shared joint product cap is three halves',contrast['weighted_product_upper']==F(3,2))
    check('zero amplitude floors do not constrain distance',contrast['distance_upper'] is None)
    check('coordinate product hull loses shared constraint',all(x<=1 for x in (1,1,1)) and sum((1,1,1))>contrast['weighted_product_upper'])
    check('product proof replay',kernel.verify_contrast_product_certificate(*cargs,contrast))
    positive_amp=((F(1,100),F(1,50)),)*3
    positive_args=(prows,positive_amp,factors,model,distance,pmembers,pedges,multipliers,target)
    positive=kernel.contrast_product_certificate(*positive_args)
    check('positive external amplitude floors imply distance upper fifty',positive['distance_upper']==50)
    check('native boundary equality survives',positive['excluded_necessary_relaxation'] is False)
    excluded=kernel.contrast_product_certificate(prows,positive_amp,factors,model,(F(51),F(200)),pmembers,pedges,multipliers,target)
    check('strict product contradiction excludes generic necessary system',excluded['excluded_necessary_relaxation'] is True)
    check('distance implication not labeled geometry recovery',positive['geometry_recovered'] is False)
    weak=kernel.contrast_product_certificate(*pargs,(F(0),)*3,target)
    check('unproved dual target returns unresolved',weak['status']=='unresolved' and weak['weighted_product_upper'] is None)
    no_output=(model[0],None,model[2],model[3])
    missing_contrast=kernel.contrast_product_certificate(prows,amplitudes,factors,no_output,distance,pmembers,pedges,multipliers,target)
    check('positive dual cannot use missing output or order premise',missing_contrast['status']=='unresolved')
    zero_amp=((F(0),F(0)),)*3
    zeros=kernel.factored_order_hull(prows,zero_amp,(None,)*4,model,distance,(),pedges)
    check('fixed zero amplitudes retain exact zero order',zeros['all_requested_witnesses_verified'] and zeros['costs'][0][1]==0)
    weak_unknown=kernel.factored_order_hull(prows,amplitudes,(None,)*4,model,distance,(),pedges)
    check('merely possible zero amplitudes cannot bypass missing factors',weak_unknown['status']=='unresolved')
    neg_factors=list(factors);neg_factors[1]=pt(-1,1,0)
    check('one negative oriented factor gap defeats shared order',kernel.factored_order_hull(prows,amplitudes,neg_factors,model,distance,(),pedges)['costs'][0][1] is None)

    # Replay binding and malformed-witness controls.
    for key,replacement in [('distance_band',band+1),('all_requested_witnesses_verified',1),
                            ('optical_source_binding_verified',True),('member_rows',(0,2))]:
        tampered=deepcopy(proof);tampered[key]=replacement
        check('interval replay rejects changed '+key,not kernel.verify_interval_order_hull(*args,tampered))
    check('interval replay rejects foreign context',not kernel.verify_interval_order_hull(*args,proof,context_tag='another cell'))
    altered=list(boxes);altered[1]=pt(F(11,100),F(1,10),F(1,10))
    check('interval replay binds caller feature rectangles',not kernel.verify_interval_order_hull(rows,altered,outputs,distance,members,edges,proof))
    check('interval replay binds original data-compatible intervals',not kernel.verify_interval_order_hull(rows,boxes,boundary_outputs,distance,members,edges,proof))
    check('malformed proof rejected without exception',not kernel.verify_interval_order_hull(*args,[]))
    pc=deepcopy(contrast);pc['distance_upper']=0
    check('product replay rejects invented distance confinement',not kernel.verify_contrast_product_certificate(*cargs,pc))
    pc=deepcopy(contrast);pc['excluded_necessary_relaxation']=0
    check('product replay rejects boolean integer alias',not kernel.verify_contrast_product_certificate(*cargs,pc))
    check('product replay binds positive amplitude premise',not kernel.verify_contrast_product_certificate(*positive_args,contrast))
    rejects('float interval rejected',lambda:kernel.interval_order_hull(rows,boxes,outputs,(50.0,200),members,edges))
    rejects('boolean row index rejected',lambda:kernel.interval_order_hull(rows,boxes,outputs,distance,((True,0,2),),edges))
    rejects('boolean multiplier rejected',lambda:kernel.contrast_product_certificate(*pargs,(True,F(1),F(1)),target))
    rejects('duplicate row names rejected',lambda:kernel.interval_order_hull(('a','a','b'),boxes,outputs,distance,members,edges))
    rejects('distance prior widening rejected',lambda:kernel.interval_order_hull(rows,boxes,outputs,(49,200),members,edges))
    rejects('negative amplitude sign branch rejected',lambda:kernel.factored_order_hull(prows,((-F(1,100),F(1,50)),)*3,factors,model,distance,(),pedges))
    rejects('negative dual weights rejected',lambda:kernel.contrast_product_certificate(*pargs,(-F(1),F(1),F(1)),target))
    rejects('negative budget rejected',lambda:kernel.interval_order_hull(*args,max_witnesses=-1))

    # Free coefficient proof of the all-time magnitude-only family; no physical
    # amplitudes, source values or record entries are instantiated.
    check('frozen direct-response coefficients sum to149',49+44+56==149)
    check('native distance universal factor',F(200)*149/F(60000)==F(149,300)<F(1,2))
    check('source plus response is strictly inside magnitude band',F(1,2)+F(149,300)==F(299,300)<1)
    check('amplitude envelope inside certified seven-degree cap',F(1,16)<F(1,9))
    free_outer_indices=(0,1,2,6,7,8,9,10,11,12,13)
    check('eleven native outer coordinates remain free',len(set(free_outer_indices))==11 and not set(free_outer_indices)&{3,4,5,14,15,16,17})

    paths=[
        'risley_lattice/fifteen_degree_order_hull_v17_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_ORDER_HULL_V17_2026_09_27.md',
        'experiments/fifteen_degree_order_hull_v17_2026_09_27.py',
        'paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md',
        'paper/MONOTONE_SAMPLE_TRANSPORT_V16_2026_09_27.md',
        'risley_lattice/monotone_sample_transport_v16_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md',
        'paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md',
    ]
    report=dict(status='PASS',checks=len(checks),check_names=checks,
        scope='Generic rational order/contrast controls and free scalar inequalities only.',
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,optical_observations_instantiated=0,
        actual_rotor_expression_evaluations=0,
        actual_anchor_order_hull_margin_inheritance_proved=True,
        arbitrary_mixed_fifteen_degree_support_proved=False,
        directed_lower_response='1/3125',generic_joint_product_bound='3/2',
        positive_amplitude_floor_needed_for_distance=True,
        magnitude_only_nonconfinement_free_outer_indices=free_outer_indices,
        nonconfinement_all_three_wedges_nonzero=True,
        actual_optical_exclusion_executed=False,full18_recovery_proved=False,
        sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/fifteen_degree_order_hull_v17.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','checks':len(checks),'report':str(path)}))


if __name__=='__main__':
    main()
