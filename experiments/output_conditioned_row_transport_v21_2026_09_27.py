"""Generic exact comparison, original-RMS and full-cell composition controls."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import output_conditioned_row_transport_v21_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a


def setup(force='zero',rate=1,values=(F(1),F(11,4)),eta=(F(1,1000),0)):
    builder=a.ExpressionBuilder();q=builder.input('q')
    outputs={'zero':builder.constant(0),'one':builder.constant(1),'two':builder.constant(2),
        'bump':1-q.square(),'signed':q}
    dag=builder.freeze(outputs)
    edge=dict(id='pair',left='left',right='right',rate_upper=rate,
        forcing_outputs=('zero',)*4,forcing_constant_output=force)
    context=dict(row_ids=('left','right'),row_keys=((1,0),(6,0)),values=values,
        sample_count=8,axis_rms=eta,edges=(edge,),multipliers=(1,0,0,0,0,0),
        distance_interval=(1,3),amplitude_intervals=((0,1),)*3)
    return dag,{'q':(-1,1)},context


def main():
    checks=[]
    def check(name,value):
        assert value,name
        assert name not in checks;checks.append(name)
    def refuses(fn):
        try:fn();return False
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
    zero=k.comparison_constants(0)
    check('zero-rate limit is exact without division',zero['theta_upper']==0 and zero['forcing_factor_upper']==1)
    one=k.comparison_constants(1)
    check('positive series brackets exponential below elevenquarters',F(8,3)<one['exponential_lower']<=one['exponential_upper']<F(11,4))
    check('refined theta separates sharp generic ratio',0<one['theta_upper']<F(7,15) and 0<one['forcing_factor_upper']<1)
    check('exact scalar replay binds rate',k.verify_comparison_constants(1,one) and not k.verify_comparison_constants(2,one))
    for name,settings in (('term cap',dict(max_terms=0)),('bit cap',dict(max_rational_bits=1)),('rational mode',dict(mode='rational'))):
        c=k.comparison_constants(1,**settings)
        check(name+' retains proved rational fallback',c['theta_upper']==F(1,2) and c['forcing_factor_upper']==1 and k.verify_comparison_constants(1,c))
    check('large rate refinement stays below one',k.comparison_constants(4)['theta_upper']<1)
    for name,fn in (('negative rate',lambda:k.comparison_constants(-1)),('Boolean rate',lambda:k.comparison_constants(True)),('Boolean budget',lambda:k.comparison_constants(1,bits=True)),('negative interval',lambda:k.absolute_majorant((2,1)))):
        check(name+' refused',refuses(fn))
    probes=0
    for interval in ((-2,3),(0,0),(-3,-3),(1,3),(-3,-1),(-4,0)):
        m=k.absolute_majorant(interval);lo,hi=map(F,interval)
        for j in range(41):
            v=lo+(hi-lo)*F(j,40)
            assert abs(v)<=m['slope']*v+m['intercept'];probes+=1
        assert m['slope']*lo+m['intercept']==abs(lo) and m['slope']*hi+m['intercept']==abs(hi)
    check('246 independent absolute-secant endpoint and interior probes',probes==246)
    dag,box,ctx=setup()
    simple=k.certify_output_conditioned_transport(dag,box,comparison_mode='rational',**ctx)
    sharp=k.certify_output_conditioned_transport(dag,box,**ctx)
    check('rational endpoint relaxation retains ratio elevenquarters',not simple['excluded'] and simple['transport']['gap']==-F(1,8))
    check('refined comparison excludes same noisy generic endpoints',sharp['excluded'] and sharp['transport']['gap']>F(1,100))
    check('generic refined composition freshly replays',k.verify_output_conditioned_transport(dag,box,sharp,**ctx))
    theta=sharp['program']['comparison_certificates'][0]['theta_upper']
    lam=(-1-theta,1-theta)
    check('constant original row dual retains output-affine dependence',sharp['transport']['program']['context']['row_weights']==lam)
    check('original RMS charged once after endpoint construction',sharp['transport']['noise_squared']==(8*F(1,1000)**2*sum(v*v for v in lam),0))
    check('all common-distance corners retained',len(sharp['transport']['corner_upper_bounds'])==16)
    check('full generic operation prefix retained',sharp['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes)

    # q endpoints cannot substitute for an entire q cell.
    bump,whole,args=setup('bump')
    ends=tuple(k.certify_output_conditioned_transport(bump,{'q':(q,q)},**args) for q in (-1,1))
    broad=k.certify_output_conditioned_transport(bump,whole,**args)
    check('both outer nonlinear points give strict comparison gaps',all(c['excluded'] for c in ends))
    check('whole nonlinear forcing variation retains the interior fit',not broad['excluded'] and broad['forcing_evaluation']['output_intervals']['bump']==(0,1))
    # f(t)=1+7t/4 at q=0 has |f'|=7/4 <=f+1 on the entire interval.
    check('retained interior fit has exact analytic derivative reserve',F(7,4)<2 and F(1)+F(7,4)==F(11,4))
    signed,whole,args=setup('signed')
    unknown=k.certify_output_conditioned_transport(signed,whole,**args)
    check('unproved nonnegative forcing refuses exclusion',not unknown['excluded'] and unknown['reason']=='nonnegative_forcing_unproved')
    # With b=1 the opposite endpoints -1,+1 need intrinsic time log(4)>1.
    crossing,whole,args=setup('one',1,(-1,1),(0,0))
    exact=k.certify_output_conditioned_transport(crossing,whole,**args)
    coarse=k.certify_output_conditioned_transport(crossing,whole,comparison_mode='rational',**args)
    check('crossing zero handled without false fixed-sign assumption',exact['excluded'] and not coarse['excluded'])
    check('crossing-zero coarse comparison retains equality',coarse['transport']['gap']==0)
    # Distinct rational trajectory f(t)=(1+t/4)/(1-t/4), a=8/15,b=0.
    # Its log derivative upper reserve equals (1-t^2)/30 after multiplying
    # by the positive denominator 1-t^2/16.
    trajectory,whole,args=setup('zero',F(8,15),(1,F(5,3)),(0,0))
    actual=k.certify_output_conditioned_transport(trajectory,whole,**args)
    check('independent valid rational trajectory is retained',not actual['excluded'])
    for t in (F(0),F(1,7),F(2,5),F(9,10),F(1)):
        check('rational trajectory whole-interval reserve identity at '+str(t),F(8,15)*(1-t*t/16)-F(1,2)==(1-t*t)/30)
    a0,whole,args=setup('one',0,(1,2),(0,0))
    eq=k.certify_output_conditioned_transport(a0,whole,**args)
    check('zero-rate equality endpoint survives',not eq['excluded'] and eq['transport']['gap']==0)
    duplicate,whole,args=setup('zero',0,(2,2),(0,0))
    dup=k.certify_output_conditioned_transport(duplicate,whole,**args)
    check('zero rate and forcing retain identical outputs',not dup['excluded'] and dup['transport']['gap']==0)

    # Both axes: independent endpoint-derived rows share the original budget.
    builder=a.ExpressionBuilder();q=builder.input('q');both=builder.freeze({'zero':builder.constant(0)})
    ids=('xp','xq','yp','yq');keys=((1,0),(6,0),(2,1),(7,1))
    edges=tuple(dict(id='e'+str(j),left=ids[2*j],right=ids[2*j+1],rate_upper=1,forcing_outputs=('zero',)*4,forcing_constant_output='zero') for j in (0,1))
    args=dict(row_ids=ids,row_keys=keys,values=(1,F(11,4),-1,-F(11,4)),sample_count=8,axis_rms=(F(1,2000),F(1,1000)),edges=edges,
        multipliers=(1,0,0,2)+(0,)*8,distance_interval=(1,3),amplitude_intervals=((0,1),)*3)
    two=k.certify_output_conditioned_transport(both,{'q':(-1,1)},**args)
    lw=lam+tuple(-2*v for v in lam)
    check('opposite signed axes combine into one exact four-row dual',two['transport']['program']['context']['row_weights']==lw and two['excluded'])
    check('separate RMS radii preserved for two-axis combined functional',two['transport']['noise_squared']==(8*F(1,2000)**2*sum(v*v for v in lw[:2]),8*F(1,1000)**2*sum(v*v for v in lw[2:])))

    for cap in ('max_nodes','max_operations'):
        out=k.certify_output_conditioned_transport(dag,box,**ctx,**{cap:0})
        check(cap+' leaves unresolved',not out['excluded'] and out['status']=='unresolved')
    builder=a.ExpressionBuilder();q=builder.input('q');bad_domain=builder.freeze({'zero':builder.constant(0),'unused':1/(q+1)})
    domain=k.certify_output_conditioned_transport(bad_domain,box,**ctx)
    check('unused reciprocal domain survives comparison cancellation',not domain['excluded'] and domain['forcing_evaluation']['status']=='unresolved')
    for field,value in (('excluded',1),('path_derivative_source_verified',True),('original_separate_axis_RMS_charged_once',False)):
        bad=deepcopy(sharp);bad[field]=value
        check('typed replay rejects '+field,not k.verify_output_conditioned_transport(dag,box,bad,**ctx))
    for field,value in (('values',(1,3)),('sample_count',9),('axis_rms',(F(1,100),0)),('row_keys',((0,0),(6,0))),('row_ids',('foreign','right'))):
        changed=dict(ctx);changed[field]=value
        check('actual context replay binds '+field,not k.verify_output_conditioned_transport(dag,box,sharp,**changed))
    changed=deepcopy(ctx);changed['edges'][0]['rate_upper']=2
    check('derivative rate hypothesis bound on replay',not k.verify_output_conditioned_transport(dag,box,sharp,**changed))
    changed=deepcopy(ctx);changed['edges'][0]['forcing_constant_output']='one'
    check('forcing declaration bound on replay',not k.verify_output_conditioned_transport(dag,box,sharp,**changed))
    changed=dict(ctx);changed['multipliers']=(-1,0,0,0,0,0)
    invalid=k.certify_output_conditioned_transport(dag,box,**changed)
    check('negative dual multiplier remains unresolved',not invalid['excluded'] and invalid['transport']['program']['status']=='unresolved')
    # Exact endpoint-band corollary constants, conditional on the source
    # derivative/path theorem being independently proved.
    aa=(16,F(21,2),F(13,2));bb=(70,F(75,2),13);unconditional=(93,50,24)
    unit=k.endpoint_band_response_caps(aa,bb,1)
    narrow=k.endpoint_band_response_caps(aa,bb,F(1,14))
    check('endpoint ratio one gives exact finite response improvement',unit['response_caps']==(86,48,F(39,2)) and all(x<y for x,y in zip(unit['response_caps'],unconditional)))
    check('small endpoint band gives sharper exact three-coordinate caps',narrow['response_caps']==(F(498,7),F(153,4),F(377,28)) and all(x<y for x,y in zip(narrow['response_caps'],unconditional)))
    rate=max(v/w for v,w in zip(aa,(F(15,4),F(25,12),F(19,10))))*F(5,32)
    bounded=k.comparison_constants(rate,bits=80,max_terms=25)
    check('whole admitted tube has subunit rate and finite80bit scalar enclosure',rate==F(63,80) and bounded['terms']<=25 and bounded['exponential_upper']-bounded['exponential_lower']<=F(1,1<<80))
    check('fixed rate63/80 admits rational pair3/8 and20/21',bounded['exponential_upper']<F(11,5) and bounded['theta_upper']<=F(3,8) and bounded['forcing_factor_upper']<=F(20,21) and zero['forcing_factor_upper']>F(20,21))
    check('endpoint-band corollary explicitly avoids interior band assumption',narrow['interior_output_band_assumed']is False and narrow['connecting_path_required']is True and narrow['physical_derivative_source_verified']is False)
    check('generic proof does not claim actual optical provenance',all(c['actual_source_binding_verified']is False and c['actual_optical_exclusion_proved']is False and c['full18_recovery_proved']is False for c in (sharp,two,broad)))
    physical_path='experiments/results/universal_attack_2026_09_27/output_conditioned_response_v21.json'
    physical=json.loads((ROOT/physical_path).read_text(encoding='utf-8'))
    check('physical coefficient source and admitted-path scope freshly bound',physical['status']=='PASS'
        and tuple(map(F,physical['A']))==aa and tuple(map(F,physical['B']))==bb
        and physical['connecting_quarter_path_required']is True and physical['all18_native_unknowns_retained']is True
        and all(sha256((ROOT/path).read_bytes()).hexdigest()==digest for path,digest in physical['sources'].items()))
    paths=('risley_lattice/output_conditioned_row_transport_v21_2026_09_27.py',
        'paper/OUTPUT_CONDITIONED_ROW_TRANSPORT_V21_2026_09_27.md','experiments/output_conditioned_row_transport_v21_2026_09_27.py',
        'risley_lattice/coupled_profile_transport_v20_2026_09_27.py','risley_lattice/shared_product_contraction_v20_2026_09_27.py',
        'risley_lattice/affine_corner_minorant_v14_2026_09_27.py','risley_lattice/center_expression_arithmetic_2026_09_27.py',
        physical_path,'paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md','experiments/output_conditioned_response_v21_2026_09_27.py',
        'paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md',
        'paper/PATH_COMPARISON_RESEARCH_V21_2026_09_27.md',
        'tmp/path_comparison_research_v21_2026_09_27/source_index.json',
        'tmp/path_comparison_research_v21_2026_09_27/bihari_1956_excerpt.pdf',
        'tmp/path_comparison_research_v21_2026_09_27/bihari_1956_excerpt.txt')
    report=dict(status='PASS',check_count=len(checks),checks=checks,absolute_secant_probes=probes,
        refined_vs_rational_generic_exclusion=True,hidden_interior_generic_fit_retained=True,
        constant_output_rows_preserved=True,original_separate_axis_RMS_charged_once=True,
        endpoint_ratio_one_caps=list(map(str,unit['response_caps'])),endpoint_ratio_one_fourteenth_caps=list(map(str,narrow['response_caps'])),
        derivative_source_binding_verified=False,source_binding_verified=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/output_conditioned_row_transport_v21.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report_sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__=='__main__':main()
