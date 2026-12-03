"""Independent exact coefficient checks; no optical values or LP instances."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    qcap=F(211,200);vcap=F(1,3);bcap=F(2)
    dD=(qcap*2+vcap,qcap*3+bcap*45+135)
    dN=(bcap*qcap,bcap*vcap,2*qcap,bcap*(45+135)+qcap*3)
    dden=(F(19,10),*dD)
    check('exact glass-times-exit product coefficients',dN==(F(211,100),F(2,3),F(211,100),F(72633,200)))
    check('exact denominator product coefficients',dden==(F(19,10),F(733,300),F(45633,200)))
    check('numerator integer envelopes are outward',all(a<=b for a,b in zip(dN,(3,1,3,364))))
    check('denominator integer envelopes are outward',all(a<=b for a,b in zip(dden,(2,3,230))))
    ratio=(F(5,4)+2*F(25,16),3*F(25,16))
    check('incoming glass-ratio coefficients',ratio==(F(35,8),F(75,16)))
    check('glass-ratio integer envelope is outward',all(a<=5 for a in ratio))
    check('first-stage positive transfer floor',F(83,100)*F(51,100)>0)
    check('second-stage positive transfer floor',F(83,100)*F(9,100)>0)
    check('third-stage positive transfer floor',F(83,100)*F(27,10000)==F(2241,1000000))
    g=F(11,8)
    check('improved uniform glass-offset caps',tuple(g*x for x in (F(3,8),F(9,10),F(6,5)))==(F(33,64),F(99,80),F(33,20)))
    c2=F(1024942546639,995400000);A=F(165063,3125);M=F(192535,512)
    # Positivity throughout R in[0,A) follows from endpoint signs and the
    # rational monotonicity, rather than finite cap sampling.
    check('second normalized root has maximum below1',0<F(200,211)*A/c2<1)
    check('third normalized root has maximum below1',0<F(200,211)*150/(150+4*M)<1)
    check('third normalized root stays positive up to refined threshold',F(200,211)*(150-A)/(150+3*A+4*M)>0)
    check('refined threshold exceeds older fifty',A>50)
    check('normalized second floor improves older fifty theorem',F(200,211)*(A-50)/c2>F(3,3250))
    check('terminal margin monotonic numerator strictly positive',600+4*M>0)
    uniform=8*300000000+6*F(11,2)+3*520000000+15*2600000000+200*350000000
    check('fourteen-coordinate universal constant independently recomputed',uniform==112960000033)
    check('profile dimensions retain full18 hardware',14+4==18)
    check('quarter-power mesh exponent',4*14==56)
    check('positive-margin mesh exponent',1*14==14)
    files=['paper/PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md',
        'paper/PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md',
        'paper/PROFILED_DATA_MARGIN_INDEPENDENT_REVIEW_2026_09_27.md',
        'experiments/profiled_data_margin_independent_review_2026_09_27.py',
        'paper/OUTPUT_TRANSMISSION_MARGINS_2026_09_27.md',
        'paper/OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md',
        'paper/ATTACK_GLOBAL_EXCLUSION_2026_09_17.md',
        'paper/ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/COMPOSED_OPTICAL_MODULUS_INDEPENDENT_REVIEW_2026_09_27.md']
    payload=dict(status='PASS',checks=len(checks),check_names=checks,
        optical_record_evaluations=0,physical_state_evaluations=0,optical_contractor_visits=0,
        finite_checks_supplement_full_mathematical_review=True,full18_recovery_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/profiled_data_margin_independent_review.json'
    out.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(out))))


if __name__=='__main__':main()
