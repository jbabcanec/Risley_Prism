"""Independent scalar-algebra review of a proposed modulus; no optical values."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    def check(label, result):
        assert result, label
        checks.append(label)
    h = S.symbols('h', real=True)
    zre, zim = (1-h*h)/(1+h*h), 2*h/(1+h*h)
    check('Cayley rotor unit identity', S.simplify(zre*zre+zim*zim-1) == 0)
    check('Cayley rotor squared derivative', S.simplify(
        S.diff(zre, h)**2+S.diff(zim, h)**2-4/(1+h*h)**2) == 0)
    check('rotor prefix Lipschitz constant through sample199', 1+F(2,3)+F(2*199,3) < 135)
    qcap = F(211,200)
    check('uniform Q and rotor normalization upper bound', qcap*qcap > F(10,9))
    check('full outer first exit root bound', 1-F(977,1000)**2 > F(213,1000)**2)
    check('glass positive denominator on raw unit extension', F(13,10)**2-1 > F(4,5)**2)
    check('glass n derivative bound', F(2)/F(4,5) < 3)
    check('glass x derivative bound', F(1)/F(4,5) < 2)
    check('face cosine difference cap', 45+qcap/3 < 46)
    check('face sine difference cap', 135+F(1,9) < 136)
    check('raw tangent difference coefficients', 1+F(2,3) < 2 and 1+46+2*136 < 320)
    check('first root Lipschitz factor', F(1)/F(213,1000) < 5)
    d1q = 2+320
    d1r = 5*d1q
    check('first raw direction modulus', d1q+F(d1r,3)+182 < 1200 and F(d1q,3)+d1r+182 < 2200)
    d2q = 2*1200+320
    check('second square-root modulus', 2*d2q < 74**2)
    check('second raw direction modulus', d2q+F(74,3)+182 < 3000 and F(d2q,3)+74+182 < 1200)
    d3q = 2*3000+320
    check('third square-root modulus', 2*d3q < 113**2)
    check('third raw direction modulus', d3q+F(113,3)+182 < 6600 and F(d3q,3)+113+182 < 2500)

    # E=R*r holds after tangent clipping as long as the raw unit pair is used.
    R, c, s, q, r = S.symbols('R c s q r', real=True)
    uraw, traw = q*c-r*s, q*s+r*c
    check('raw branch numerator after clipping', S.expand(
        R*c*traw-R*s*uraw-R*r-R*r*(c*c+s*s-1)) == 0)
    # Numerator BE and denominator clip(t)*clip(D), with quotient clipped to [0,2].
    at = 2*qcap + 2*F(19,10)
    au = F(2,3)
    ax = 2*qcap + 2*(2*qcap+F(1,3))
    ar = 2*(45+135)+3*qcap + 2*(3*qcap+2*45+135)
    check('independently derived gain difference coefficients',
          (at,au,ax,ar) == (F(591,100),F(2,3),F(2099,300),F(163899,200)))
    check('published gain coefficients dominate independently derived ones', at<7 and au<1 and ax<9 and ar<824)
    denom = F(27,10000)*F(83,100)
    check('gain modulus after positive denominator projection',
          (7*2500+6600+9*3000+824)/denom < 24000000)
    xb_x, xb_r = F(5,4)+F(25,16)*2, F(25,16)*3
    check('x over B difference bound', xb_x<5 and xb_r<5)
    check('glass offset modulus', F(5,4)*24000000+2*(5*3000+5) < 32000000)
    check('third slope quotient modulus', (6600+F(10000,27)*2500)/F(27,10000) < 350000000)
    check('product gain modulus', 12*24000000 < 300000000)
    check('H affine transfer modulus', 7*32000000+12*24000000 < 520000000)
    check('J affine transfer modulus', 6*350000000+(4*F(17,10)+F(166,15))*24000000 < 2600000000)
    total = 8*300000000+F(11,2)*7+3*520000000+15*2600000000+F(434,15)+200*350000000+F(10000,27)
    check('final full-record max-norm modulus', total < 120000000000)

    # Correct sign of the optional universal gain theorem, checked independently.
    m, C, t, u = S.symbols('m C t u', real=True)
    B, x = t+C, u-m*C
    check('universal gain numerator sign', S.expand(m*(t*x-B*u)+m*C*(u+m*t)) == 0)
    paths = ('paper/COMPOSED_OPTICAL_PROGRESS_RECOMMENDATION_2026_09_27.md',
             'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
             'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md',
             'experiments/composed_optical_modulus_independent_review_2026_09_27.py',
             'paper/COMPOSED_OPTICAL_MODULUS_INDEPENDENT_REVIEW_2026_09_27.md')
    report = dict(status='PASS', independent_review=True, check_count=len(checks), checks=checks,
        exact_derived_output_coefficient=str(total), proposed_output_coefficient=120000000000,
        exponent='1/4', optical_records=0, optical_states=0, optical_forward_calls=0,
        extension_evaluations=0, optical_graph_contractions=0,
        executable_enclosure_implemented=False, full18_recovery_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_27/composed_optical_modulus_independent_review.json'
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'independent exact modulus checks; derived coefficient', total)


if __name__ == '__main__':
    main()
