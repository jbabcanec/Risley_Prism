"""Independent generic/free-algebra audit. No optical source or data is used."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as sp
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import output_conditioned_row_transport_v21_2026_09_27 as k
from risley_lattice import center_expression_arithmetic_2026_09_27 as a


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    def zero(name,expr):check(name,sp.cancel(expr)==0)

    # Free endpoint comparison algebra; E denotes exp(rate), without evaluating it.
    E,u,v,c=sp.symbols('E u v c',positive=True)
    theta=(E-1)/(E+1)
    zero('same-sign comparison is the integrating-factor inequality',
         (E+1)*(theta*(u+v+2*c)-(u-v))-2*(E*(v+c)-(u+c)))
    zero('opposite-sign comparison threshold',
         (E+1)*(theta*(u+v+2*c)-(u+v))-2*(c*(E-1)-u-v))
    zero('opposite-sign intrinsic product retains positive cross term',
         c*((1+u/c)*(1+v/c)-1)-(u+v)-u*v/c)
    x=sp.symbols('x',nonnegative=True)
    zero('exponential extremal reaches symmetric bound',
         theta*((E*(v+c)-c)+v+2*c)-((E*(v+c)-c)-v))
    # The derivative of x-tanh(x) is tanh(x)^2>=0, so both rational
    # fallback coefficients enlarge nonnegative terms in the proved bound.
    zero('rational fallback elementary monotonicity identity',
         sp.diff(x-sp.tanh(x),x)-sp.tanh(x)**2)

    for rate in (F(1,3),F(2,3),F(3),F(7,2)):
        cert=k.comparison_constants(rate)
        term=total=F(1)
        for j in range(1,129):term=term*rate/j;total+=term
        tail=term*rate/129/(1-rate/130)
        check('distinct 128-term exponential bracket agrees '+str(rate),
              cert['exponential_lower']<=total+tail and cert['exponential_upper']>=total)
        check('comparison coefficients remain valid rational improvements '+str(rate),
              0<cert['theta_upper']<=rate/2 and 0<cert['forcing_factor_upper']<=1)
        check('fresh scalar reconstruction '+str(rate),k.verify_comparison_constants(rate,cert))
    capped=k.comparison_constants(30,max_terms=2)
    check('large rate before usable tail stays at fallback',capped['theta_upper']==15 and capped['forcing_factor_upper']==1)
    altered=deepcopy(capped);altered['zero_crossings_retained']=1
    check('scalar replay rejects bool-int alias',not k.verify_comparison_constants(30,altered))
    tube_weights=(F(15,4),F(25,12),F(19,10));AA=(F(16),F(21,2),F(13,2))
    rate_cap=max(x/y for x,y in zip(AA,tube_weights))*F(5,32)
    check('complete admitted v21 tube rate bounded by63over80',rate_cap==F(63,80))
    term=F(1)
    for j in range(1,26):term=term*rate_cap/j
    check('25-term scalar exponential remainder below2toMinus80',term/(1-rate_cap/26)<F(1,2**80))
    term=total=F(1)
    for j in range(1,25):term=term*rate_cap/j;total+=term
    exp_upper=total+term*rate_cap/25/(1-rate_cap/26)
    check('fixed maximal-rate comparison coefficients require fixed rate',
          exp_upper<F(11,5) and (F(11,5)-1)/(F(11,5)+1)==F(3,8)
          and 2*F(3,8)/rate_cap==F(20,21)<1)

    builder=a.ExpressionBuilder();q=builder.input('q')
    dag=builder.freeze({'zero':builder.constant(0),'one':builder.constant(1),'q':q,'rest':1-q})
    ids=('top','middle','bottom');keys=((0,0),(3,0),(7,0))
    edges=(dict(id='upper',left='middle',right='top',rate_upper=0,forcing_outputs=('zero',)*4,forcing_constant_output='zero'),
           dict(id='lower',left='bottom',right='middle',rate_upper=0,forcing_outputs=('zero',)*4,forcing_constant_output='zero'))
    base=dict(row_ids=ids,row_keys=keys,values=(1,0,-1),sample_count=8,axis_rms=(F(3,8),0),edges=edges,
              distance_interval=(2,3),amplitude_intervals=((0,1),)*3)
    mu=(1,0,1,0)+(0,)*6
    joined=k.certify_output_conditioned_transport(dag,{'q':(0,1)},multipliers=mu,**base)
    check('two generic stationary edges exclude only after shared-noise combination',joined['excluded'])
    check('interior row cancels before one original RMS support',
          joined['transport']['program']['context']['row_weights']==(1,0,-1)
          and joined['transport']['noise_squared']==(F(9,4),0)
          and joined['transport']['gap']==2)
    individual=[]
    for choice in (0,2):
        weights=tuple(1 if i==choice else 0 for i in range(10))
        individual.append(k.certify_output_conditioned_transport(dag,{'q':(0,1)},multipliers=weights,**base))
    check('each edge alone survives same original noise budget',all(not r['excluded'] for r in individual))
    equal=dict(base,axis_rms=(F(1,2),0))
    equality=k.certify_output_conditioned_transport(dag,{'q':(0,1)},multipliers=mu,**equal)
    check('exact shared-noise equality is retained',not equality['excluded'] and equality['transport']['noise_squared']==(4,0))
    check('full operation prefix and all common product vertices retained',
          joined['program']['dag'].nodes[:len(dag.nodes)]==dag.nodes and len(joined['transport']['corner_upper_bounds'])==16)
    check('fresh generic joined certificate replays',k.verify_output_conditioned_transport(dag,{'q':(0,1)},joined,multipliers=mu,**base))
    for field,value in [('excluded',1),('path_derivative_source_verified',True),('actual_source_binding_verified',True),('original_separate_axis_RMS_charged_once',1)]:
        altered=deepcopy(joined);altered[field]=value
        check('typed certificate tampering refused '+field,not k.verify_output_conditioned_transport(dag,{'q':(0,1)},altered,multipliers=mu,**base))
    for field,value in [('values',(1,0,-2)),('sample_count',9),('axis_rms',(F(1,2),0)),('row_keys',((1,0),(3,0),(7,0))),('distance_interval',(2,4))]:
        changed=dict(base);changed[field]=value
        check('caller binding refused '+field,not k.verify_output_conditioned_transport(dag,{'q':(0,1)},joined,multipliers=mu,**changed))
    check('input-cell binding refused',not k.verify_output_conditioned_transport(dag,{'q':(0,F(1,2))},joined,multipliers=mu,**base))

    # Generic affine paths: sufficient derivative condition is checked over
    # the entire interval, including sign crossings and zero forcing.
    path_cases=0
    for left,right,rate in [(-3,2,1),(2,-3,1),(-2,-1,F(1,2)),(1,4,F(3,2)),
                            (0,0,3),(0,2,0),(3,3,0),(2,3,F(1,3)),
                            (-3,-2,1),(1,-1,F(2,3)),(0,-3,F(1,4)),(-1,0,4)]:
        left,right,rate=map(F,(left,right,rate))
        minabs=min(abs(left),abs(right)) if left*right>0 else F(0)
        forcing=max(F(0),abs(right-left)-rate*minabs)
        bb=a.ExpressionBuilder();qq=bb.input('q')
        generic=bb.freeze({'zero':bb.constant(0),'forcing':bb.constant(forcing)})
        edge=dict(id='generic',left='l',right='r',rate_upper=rate,forcing_outputs=('zero',)*4,forcing_constant_output='forcing')
        context=dict(row_ids=('l','r'),row_keys=((0,1),(2,1)),values=(left,right),sample_count=3,
            axis_rms=(0,0),edges=(edge,),multipliers=((1,0) if right>=left else (0,1))+(0,)*4,
            distance_interval=(2,2),amplitude_intervals=((0,0),)*3)
        result=k.certify_output_conditioned_transport(generic,{'q':(0,1)},**context)
        assert not result['excluded']
        assert abs(right-left)<=rate*minabs+forcing
        path_cases+=1
    check('twelve valid generic affine paths retained including both zero-crossing orientations',path_cases==12)

    # Source-prefix domains are obligations even when their outputs are unused.
    bb=a.ExpressionBuilder();qq=bb.input('q')
    invalid=bb.freeze({'zero':bb.constant(0),'one':bb.constant(1),'unused_root':qq.sqrt()})
    out=k.certify_output_conditioned_transport(invalid,{'q':(-1,1)},multipliers=mu,**base)
    check('unused negative-root domain cannot authorize an endpoint exclusion',not out['excluded'] and out['forcing_evaluation']['status']=='unresolved')
    badedges=deepcopy(edges);badedges[0]['forcing_constant_output']='q'
    out=k.certify_output_conditioned_transport(dag,{'q':(-1,1)},multipliers=mu,**dict(base,edges=badedges))
    check('whole-cell forcing sign remains required',not out['excluded'] and out['reason']=='nonnegative_forcing_unproved')
    for change in ({'max_operations':0},{'max_nodes':0}):
        out=k.certify_output_conditioned_transport(dag,{'q':(0,1)},multipliers=mu,**base,**change)
        check('resource cap unresolved '+next(iter(change)),not out['excluded'] and out['status']=='unresolved')
    # Compiled absolute secants are algebraic inequalities, not independent
    # noise vectors. Check four different asymmetric intervals exactly.
    for lo,hi in ((-7,2),(-2,7),(-4,-1),(1,4)):
        major=k.absolute_majorant((lo,hi))
        for t in (F(0),F(1,6),F(2,3),F(1)):
            point=lo+(hi-lo)*t
            assert abs(point)<=major['slope']*point+major['intercept']
    check('sixteen asymmetric generic chord comparisons',True)
    cap=k.endpoint_band_response_caps((16,F(21,2),F(13,2)),(70,F(75,2),13),F(1,14))
    check('finite endpoint-only response corollary exact',cap['response_caps']==(F(498,7),F(153,4),F(377,28)))
    check('physical provenance never inferred from generic success',all(joined[key] is False for key in ('path_derivative_source_verified','actual_source_binding_verified','actual_optical_exclusion_proved','full18_recovery_proved')))

    paths=(
      'risley_lattice/output_conditioned_row_transport_v21_2026_09_27.py',
      'paper/OUTPUT_CONDITIONED_ROW_TRANSPORT_V21_2026_09_27.md',
      'experiments/output_conditioned_row_transport_v21_2026_09_27.py',
      'experiments/results/universal_attack_2026_09_27/output_conditioned_row_transport_v21.json',
      'paper/OUTPUT_CONDITIONED_RESPONSE_V21_2026_09_27.md',
      'experiments/results/universal_attack_2026_09_27/output_conditioned_response_v21.json',
      'paper/OUTPUT_CONDITIONED_ROW_TRANSPORT_INDEPENDENT_AUDIT_V21_2026_09_27.md',
      'experiments/output_conditioned_row_transport_independent_audit_v21_2026_09_27.py',
      'risley_lattice/coupled_profile_transport_v20_2026_09_27.py',
      'risley_lattice/center_expression_arithmetic_2026_09_27.py',
      'tmp/risley_inverse_research_v21_2026_09_27/luo_2026_fulltext.txt')
    report=dict(status='PASS',checks=len(checks),check_names=checks,generic_affine_paths=path_cases,
        independent_chord_comparisons=16,luo_primary_scope_independently_reviewed=True,
        source_binding_verified=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,optical_states=0,optical_records=0,
        optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/output_conditioned_row_transport_independent_audit_v21.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report_sha256=hashlib.sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':main()
