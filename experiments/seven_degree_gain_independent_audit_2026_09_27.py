"""Independent all-domain scalar gain and deterministic-noise audit.

No optical modules, states, observations, expressions or derivatives run.
Only free identities and exact rational envelope constants are evaluated.
"""
from fractions import Fraction as F
from functools import reduce
from operator import mul
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    a,B,c,s,q,R,T,v,n=sp.symbols('a B c s q R T v n',real=True)
    check('free internal rotation preserves refracted norm',sp.expand((a*c+B*s)**2+(B*c-a*s)**2-(a*a+B*B)*(c*c+s*s))==0)
    check('free exit rotation preserves air unit norm',sp.expand((q*c-R*s)**2+(q*s+R*c)**2-(q*q+R*R)*(c*c+s*s))==0)
    check('first reciprocal factor is positive T divided by B',sp.cancel((c-a*s/B)-(B*c-a*s)/B)==0)
    check('second reciprocal factor is positive v divided by R',sp.cancel((c+q*s/R)-(R*c+q*s)/R)==0)
    check('correlated gain factorization exact',sp.cancel(B*R/((B*c-a*s)*(R*c+q*s))-1/((c-a*s/B)*(c+q*s/R)))==0)
    # Independent rational inequalities from the frozen sequential chain.
    incoming=(F(7,16),F(7,12),F(3,4))
    glass=(F(6,5),F(8,7),F(21,20))
    earlier_q=(F(85,128),F(311,384),F(125,128))
    qcaps=(F(2,3),F(13,16),F(125,128))
    Rfloors=(F(11,15),F(9,16),F(1,5))
    check('native stored binary glass lower exceeds exact13/10',F(1.3)>F(13,10))
    check('native25degree initial sine cap from rational pi bound',F(25,180)*F(22,7)<incoming[0])
    check('seven-degree effective sine cap from rational pi bound',F(7,180)*F(22,7)<F(1,8))
    check('stage1 output passes stage2 incoming bound',F(1099,1920)<incoming[1])
    check('stage2 output passes stage3 incoming bound',F(71,96)<incoming[2])
    denominator_caps=[];gains=[]
    for i,(A,L,Q,Qcap,r) in enumerate(zip(incoming,glass,earlier_q,qcaps,Rfloors)):
        check(f'glass-root square gap stage{i}',F(13,10)**2-A*A-L*L>0)
        check(f'exit-root square gap stage{i}',1-Q*Q-r*r>0)
        check(f'exit-sine weakening stage{i}',Q<=Qcap)
        f1=1+A/(8*L);f2=1+Qcap/(8*r)
        denominator_caps.append((f1,f2));gains.append(1/(f1*f2))
        check(f'factor denominators strictly positive stage{i}',f1>0 and f2>0)
    expected=((F(803,768),F(49,44)),(F(817,768),F(85,72)),(F(61,56),F(1649,1024)))
    check('independent stage factor reconstruction',tuple(denominator_caps)==expected)
    check('all three exact reciprocal products',tuple(gains)==(F(3072,3577),F(55296,69445),F(57344,100589)))
    gain=reduce(mul,gains,F(1));old=F(16,145)**3
    check('exact lower product reconstructed',gain==F(1391569403904,3569540986655))
    check('strict gap above3/8',gain-F(3,8)>0)
    check('precise improvement is between290and291',290<gain/old<291)
    check('inverse noise constant below8/3',1/gain<F(8,3))
    check('old source multiplier divided by improvement equals new one',1/old/(gain/old)==1/gain)
    check('existing upper gain reciprocal lower is512/1331',1/F(11,8)**3==F(512,1331))
    check('zero-wedge gain remains exactly one',sp.cancel((B*R/(v*T)).subs({R:v,T:B})-1)==0)
    # No positivity is inferred from a squared identity: the frozen branch
    # separately supplies B,T,R,v>0, and the unit relation gives v<=1.
    check('lever denominator cancels one power of v',sp.cancel((B*R/(v*T))**2*v**3-B*B*R*R*v/(T*T))==0)
    slack=(n*n-1)*(1-R*R)+n*n*R*R*(1-v)+a*a*R*R*v
    check('free nonnegative-slack expansion exact',sp.expand((R*R+n*n-1)-(n*n-a*a)*R*R*v-slack)==0)
    check('intermediate root inequality exact',(sp.expand((R*R+n*n-1)-n*n*R*R-(n*n-1)*(1-R*R)))==0)
    # Angular reciprocity uses fixed optics and sine coordinates.
    dq_da=c-a*s/B;db_dq=c+q*s/R
    check('angular chain product is reciprocal gain',sp.cancel(dq_da*db_dq-(B*c-a*s)*(R*c+q*s)/(B*R))==0)
    check('new angular upper and old angular lower are ordered',F(512,1331)<F(1)/gain<F(8,3))
    check('older atan denominator bound remains a valid weaker floor',1+41**2==1682 and F(3,8)/1682==F(3,13456))
    # Sharper directional and signed-position envelopes, still no state values.
    check('normal-gap cap4/3 has a strict rational square gap',F(8,15)+F(16,9)-F(585,256)==F(299,11520)>0)
    check('final sine cap retains sharper stage2 incoming bound',F(71,96)+F(1,8)*F(4,3)==F(29,32))
    check('final positive vertical is greater than2/5',1-F(29,32)**2-F(2,5)**2==F(479,25600)>0)
    check('first vertical bound follows its incoming-to-stage2 cap',1-F(7,12)**2-F(3,4)**2==F(7,72)>0)
    check('second vertical bound uses sharper frozen outgoing cap',1-F(71,96)**2-F(21,32)**2==F(103,4608)>0)
    check('propagation slope ratios reconstructed',
          (F(7,12)/F(3,4),F(3,4)/F(21,32),F(29,32)/F(2,5))==(F(7,9),F(8,7),F(145,64)))
    plate=tuple(3*A/(50*Blow) for A,Blow in zip(incoming,glass))
    check('normalized glass increments derived from native d lower',plate==(F(7,320),F(49,1600),F(3,70)))
    P0=(5+6*F(15,32))/50
    check('normalized initial position cap exact',P0==F(5,32))
    positions=[];position=P0
    for glass_increment,air in zip(plate,(F(7,30),F(12,35),F(145,64))):
        position=F(11,8)*(position+glass_increment)+air;positions.append(position)
    check('all three improved position recurrences reconstructed',tuple(positions)==(F(3673,7680),F(2241937,2150400),F(64651067,17203200)))
    flatcap=F(36,50)*F(15,32)+F(9,50)*F(7,16)/F(6,5)
    check('flat reference contains no final d times beam term',flatcap==F(129,320)<F(333,800))
    argument=position+F(333,800)
    check('strict normalized argument margin below21/5',argument==F(71811899,17203200) and F(21,5)-argument==F(441541,17203200)>0)
    check('improved normalized atan slope floor retains its denominator',F(3,8)/(1+F(21,5)**2)==F(75,3728)>F(1,50))
    # Deterministic RMS follows from a free Cauchy square identity.
    e=sp.symbols('e0:3',real=True);w=sp.symbols('w0:3',real=True)
    cauchy=sum(x*x for x in e)*sum(x*x for x in w)-sum(x*y for x,y in zip(e,w))**2
    sos=sum((e[i]*w[j]-e[j]*w[i])**2 for i in range(3) for j in range(i+1,3))
    check('independent deterministic Cauchy sum of squares',sp.expand(cauchy-sos)==0)
    d,eta,G=sp.symbols('d eta G',positive=True)
    check('normalized mean error converts to physical source units',sp.cancel(d*eta/(d*G)-eta/G)==0)
    xx=sp.symbols('argument',real=True)
    check('atan data transform is globally one-Lipschitz',sp.cancel(1-1/(1+xx*xx)-xx*xx/(1+xx*xx))==0)
    check('atan inverse physical source error factor cancels d',sp.cancel(d*50*eta/d-50*eta)==0)
    Y,beta,p1,p2,ee1,ee2=sp.symbols('Y beta p1 p2 e1 e2',real=True)
    check('same-record source difference is the noise difference divided by G',
          sp.expand(G*(p1-p2)-((Y-beta-G*p2)-(Y-beta-G*p1)))==0)
    check('two-noise square bound is a nonnegative square',
          sp.expand(2*(ee1**2+ee2**2)-(ee1-ee2)**2-(ee1+ee2)**2)==0)
    # Projection is a separate abstract scalar operation, not an optical state.
    clip=lambda t:max(F(-2),min(F(3),t))
    cases=((F(-2),F(0)),(F(3),F(0)),(F(0),F(0)),(F(-2),F(-4)),(F(3),F(4)),(F(-1),F(6)),(F(2),F(-6)),(F(1),F(1,2)))
    check('abstract projection obeys nonstrict error and width caps',all(abs(clip(p+delta)-p)<=min(F(5),abs(delta)) for p,delta in cases))
    check('zero-error and saturated-width cases require nonstrict bounds',clip(F(-2))==F(-2) and abs(clip(F(-1)+6)-F(-1))==4)
    # The report is checked as evidence, not used as a mathematical premise.
    author=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_gain_refinement.json'
    author_report=json.loads(author.read_text())
    check('author final report passes42 controls',author_report['status']=='PASS' and author_report['check_count']==42)
    check('author report source bindings current',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in author_report['source_sha256'].items()))
    check('author gain and native-scope declarations agree',F(author_report['exact_three_prism_gain_lower'])==gain and author_report['all_real_times'] is True and author_report['full_native_seven_degree_branch_scope'] is True)
    check('author final slope and outgoing vertical declarations agree',F(author_report['normalized_atan_source_slope_lower'])==F(1,50) and F(author_report['sharper_normalized_atan_source_slope_lower'])==F(75,3728) and F(author_report['final_outgoing_vertical_lower'])==F(2,5))
    check('no numerical optical execution or joint inverse claim in author report',all(author_report[k]==0 for k in ('optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes')) and author_report['coupled_wedge_inverse_proved'] is False and author_report['full18_inverse_proved'] is False)
    paths=('paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'experiments/seven_degree_gain_refinement_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md',
        'paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/seven_degree_gain_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        author_report_sha256=hashlib.sha256(author.read_bytes()).hexdigest(),
        exact_three_prism_gain_lower=str(gain),simple_gain_lower='3/8',
        gain_improvement_over_old_floor=str(gain/old),physical_source_noise_multiplier=str(1/gain),
        angular_sine_derivative_bounds=['512/1331','8/3'],
        normalized_source_atan_derivative_floor='1/50',sharper_normalized_source_atan_derivative_floor='75/3728',
        final_outgoing_vertical_lower='2/5',atan_argument_upper='21/5',
        normalized_position_caps=list(map(str,(P0,)+tuple(positions))),
        optical_records=0,optical_states=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        coupled_inverse_proved=False,full18_inverse_proved=False,
        scope_correction='Doubled-noise candidate comparison requires the same observed record and the same fixed hardware/wedges.')
    out=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_gain_independent_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(out))))


if __name__=='__main__':main()
