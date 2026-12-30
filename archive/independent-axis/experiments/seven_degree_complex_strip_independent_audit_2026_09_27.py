"""Independent primitive error-majorant audit; no optical evaluator imports."""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'


def product_error(real_a, error_a, real_b, error_b):
    # |(a+da)(b+db)-ab|; all four arguments are scalar upper envelopes.
    return real_a*error_b + real_b*error_a + error_a*error_b


def main():
    author = json.loads((BASE/'seven_degree_complex_strip.json').read_text())
    checks = []

    def check(name, value):
        assert value, name
        checks.append(name)

    S, C, N, U = F(1,8), F(99,100), F(29,16), F(11,8)
    e, f = F(1,1000), F(13,50000)
    incoming = (F(7,16), F(7,12), F(3,4))
    roots_B = (F(6,5), F(8,7), F(21,20))
    qcap = (F(2,3), F(13,16), F(125,128))
    roots_R = (F(11,15), F(9,16), F(1,5))
    vertical = (F(13,16), F(2,3), F(2,5))
    errors = (F(0), F(9,2500), F(1,100))
    outgoing_error = (F(9,2500), F(1,100), F(1,30))
    gain_caps = (F(7,5), F(8,5), F(4))
    rho = F(1,128)
    check('phase strip gives claimed effective-sine radius', S*rho/(1-rho) == F(1,1016) < e)
    c_error = product_error(S,e,S,e)
    check('face root remains in positive-real disk', c_error < C*C)
    check('face-root perturbation is smaller than declared cap', c_error/C < f)
    for i in range(3):
        x = errors[i]
        db_rad = product_error(incoming[i],x,incoming[i],x)
        db = db_rad/roots_B[i]
        dq = product_error(incoming[i],x,1,f)+product_error(N,db,S,e)
        dt = product_error(N,db,1,f)+product_error(incoming[i],x,S,e)
        dr_rad = product_error(qcap[i],dq,qcap[i],dq)
        dr = dr_rad/roots_R[i]
        dy = product_error(qcap[i],dq,1,f)+product_error(1,dr,S,e)
        dv = product_error(qcap[i],dq,S,e)+product_error(1,dr,1,f)
        t_lower = C*roots_B[i]-incoming[i]*S
        check(f'glass root disk covers whole complex stage {i}', db_rad < roots_B[i]**2)
        check(f'exit root disk covers whole complex stage {i}', dr_rad < roots_R[i]**2)
        check(f'outgoing direction closes induction {i}', dy < outgoing_error[i])
        check(f'both denominator perturbations have strict slack {i}', dt < t_lower and dv < vertical[i])
        dm = (product_error(N,db,1,dr)+U*product_error(1,dv,N,dt))/((vertical[i]-dv)*(t_lower-dt))
        check(f'correlated quotient gives complex gain cap {i}', U+dm < gain_caps[i])
        expected = author['stage_error_envelopes'][i]
        actual = dict(B_error=db,q_error=dq,T_error=dt,R_error=dr,
                      outgoing_error=dy,vertical_error=dv,gain_error=dm)
        check(f'primitive composition reproduces all saved fractions {i}',
              all(value == F(expected[name]) for name,value in actual.items()))
        check(f'saved positive root and denominator slacks {i}', all(F(expected[name]) > 0
              for name in ('glass_radicand_slack','exit_radicand_slack',
                           'T_denominator_lower','vertical_lower')))
    p1 = F(7,5)*(F(125,16)+F(35,32))+15*F(3,4)
    p2 = F(8,5)*(24+F(8,5))+15*F(5,4)
    p3 = 4*(60+F(57,25))+200*F(47,13)
    check('first two whole-position steps close', p1 < 24 and p2 < 60)
    check('final absolute position below1000', p3 == F(315964,325) < 1000)
    check('both axes complex signal below2000', 2*p3 < 2000)
    check('position fractions independently agree', [str(p1),str(p2),str(p3)] == author['complex_position_majorants'])

    def tail(r):
        return 2000*(((1+r)/(1-r))**3 - 1 - sum((4*j*j+2)*r**j for j in range(1,4)))
    lo, hi = tail(F(127,128)), tail(F(128,129))
    check('tail majorant independent rational range', 33*10**9 < lo < hi < 34*10**9)
    check('tail rational endpoints agree with report', [str(lo),str(hi)] == author['order_three_tail_majorant_range'])
    check('real physical range and phase-strip range are distinct', author['physical_wedge_degrees'] == [-7,7]
          and author['rho_radians'] == '1/128' and author['complex_hardware_domain_claimed'] is False)
    check('loose majorant is not asserted as physical lower bound', author['actual_tail_lower_bound_claimed'] is False
          and author['useful_order_three_accuracy_proved'] is False and author['full18_identifiability_proved'] is False)
    paths = ['paper/SEVEN_DEGREE_COMPLEX_STRIP_INDEPENDENT_AUDIT_2026_09_27.md',
             'experiments/seven_degree_complex_strip_independent_audit_2026_09_27.py',
             'paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md',
             'experiments/seven_degree_complex_strip_2026_09_27.py',
             'experiments/results/universal_attack_2026_09_27/seven_degree_complex_strip.json']
    report = dict(status='PASS',check_count=len(checks),checks=checks,
                  source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                  rho_radians='1/128',axis_norm_cap=1000,complex_signal_norm_cap=2000,
                  optical_numerical_evaluations=0,observations_instantiated=0,
                  useful_small_tail_proved=False,full18_recovery_proved=False)
    target = BASE/'seven_degree_complex_strip_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(target))))


if __name__ == '__main__':
    main()
