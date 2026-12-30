"""Independent sign-safe scalar proof of the stronger staircase floors."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):assert bool(value),name;checks.append(name)
    n,T,R=S.symbols('n T R',positive=True)
    check('Delta comparison from positive denominator',S.cancel((n*n-1)/(T+R)-(n-1)-(n-1)*(n+1-T-R)/(T+R))==0)
    check('native binary lower index encloses rational floor',F(1.3)>=F(13,10))
    check('native binary upper index lies below plate cap',F(1.8)<F(29,16))
    check('face lower factor follows correlated ratio',F(3,10)*(1-F(13,50)/F(24,25))==F(7,32))
    B=S.symbols('B',positive=True)
    check('independent flat plate excess factorization',S.expand((3*n*n/B**3-3/n)*n*B**3-3*(n-B)*(n*n+n*B+B*B))==0)
    d,g=S.symbols('d g',real=True)
    q=[S.Rational(285,32)];q.append(S.Rational(11,8)*q[-1]+g+2);q.append(S.Rational(11,8)*q[-1]+g+2)
    rounded=(F(59,200),F(6,25),F(21,1000));minima=[];brackets=[]
    for j,lower in enumerate(rounded):
        remaining=2-j;P=d+remaining*g-S.Rational(13,16)*q[j]
        slope=S.diff(P,g);gstar=2 if slope>=0 else 15
        pmin=S.expand(P.subs({d:50,g:gstar}));brackets.append(str(pmin))
        check('positive worst contact bracket stage '+str(j+1),pmin>0)
        check('whole contact rectangle positive decomposition stage '+str(j+1),S.expand(P-pmin-(d-50)-slope*(g-gstar))==0)
        numerator=S.Rational(3,10)*P+S.Rational(7,32)*remaining*S.Rational(48,29)
        exact=S.cancel(numerator.subs({d:50,g:gstar})/50);minima.append(str(exact))
        check('exact floor below three tenths stage '+str(j+1),S.Rational(lower)<exact<S.Rational(3,10))
        # A positive affine proof over the whole rectangle, independent of
        # the author's sequential rational minimization argument.
        slack=S.cancel(numerator-S.Rational(lower)*d)
        reserve=S.cancel(slack.subs({d:50,g:gstar}))
        decomposition=(S.Rational(3,10)-S.Rational(lower))*(d-50)+S.Rational(3,10)*slope*(g-gstar)+reserve
        check('whole lower bound affine certificate stage '+str(j+1),reserve>0 and S.expand(slack-decomposition)==0)
        check('exact ratio minimum proved by affine certificate stage '+str(j+1),S.expand(numerator-exact*d-((S.Rational(3,10)-exact)*(d-50)+S.Rational(3,10)*slope*(g-gstar)))==0)
    check('independent contact minima match',brackets==['23943/512','158925/4096','115151/32768'])
    check('independent ratio minima match',minima==['2190561/7424000','2851311/11878400','345453/16384000'])
    check('uniform closed intervals are nonempty and nested',all(F(1,3125)<l<u for l,u in zip(rounded,(F(11,2),F(11,2),F(6)))))
    check('direct terminal prior floor remains stronger',F(21,1000)<F(8337,88000))
    # Exact generic extrema of independently varying gains. Not optical.
    comparisons=0
    for factors in product((F(-3,2),F(0),F(2,3)),repeat=3):
        old=max(sum(a*b for a,b in zip(factors,gains)) for gains in product(*((F(1,3125),u) for u in (F(11,2),F(11,2),F(6)))))
        new=max(sum(a*b for a,b in zip(factors,gains)) for gains in product(*((l,u) for l,u in zip(rounded,(F(11,2),F(11,2),F(6))))))
        assert new<=old;comparisons+=1
    check('independent complete vertex support nesting',comparisons==27)
    report_path='experiments/results/universal_attack_2026_09_27/reverse_flattening_gain_tightening_v19.json'
    author=json.loads((ROOT/report_path).read_text(encoding='utf-8'))
    check('author evidence and all source hashes are current',author['status']=='PASS' and all(sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in author['source_sha256'].items()))
    check('author restricts new floors to staircase responses',author['general_unflattened_early_response_claimed'] is False and author['arbitrary_pair_inverse_claimed'] is False and author['calibrated_hardware_coordinates']==0)
    paths=['experiments/reverse_flattening_gain_independent_audit_v19_2026_09_27.py',
        'paper/REVERSE_FLATTENING_GAIN_INDEPENDENT_AUDIT_V19_2026_09_27.md',
        'paper/REVERSE_FLATTENING_GAIN_TIGHTENING_V19_2026_09_27.md',
        'experiments/reverse_flattening_gain_tightening_v19_2026_09_27.py',
        'paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',report_path]
    result=dict(status='PASS',check_count=len(checks),checks=checks,generic_support_comparisons=comparisons,
        whole_geometry_positive_affine_certificates=True,staircase_only_scope_verified=True,
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/reverse_flattening_gain_independent_audit_v19.json'
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),generic_comparisons=comparisons)))


if __name__=='__main__':main()
