"""Focused free-algebra controls for the source-specific support factorization."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    # Finite generic scalar controls do not establish the theorem: its proof
    # uses order preservation under multiplication by a nonnegative scalar.
    scalar=0
    for d,a,b in product((F(0),F(1,3),F(2),F(7,2)),(F(-3),F(0),F(2,3)),(F(-2),F(0),F(5))):
        assert max(d*a,d*b)==d*max(a,b)
        scalar+=1
    check('36 exact nonnegative homogeneity comparisons',scalar==36)
    check('negative distance defeats max factorization',max(-F(1),-F(2))!=-max(F(1),F(2)))
    d,g,px,py,tx,ty,Cx,Cy,wx,wy,support=S.symbols('d g px py tx ty Cx Cy wx wy support',real=True)
    original=wx*(px+(6+2*g+d)*tx+Cx)+wy*(py+(6+2*g+d)*ty+Cy)+d*support
    beta=wx*(6*tx+Cx)+wy*(6*ty+Cy)
    cd=wx*tx+wy*ty+support;cg=2*(wx*tx+wy*ty)
    factored=beta+cd*d+cg*g+wx*px+wy*py
    check('free complete common-baseline support identity',S.expand(original-factored)==0)
    coords=(d,g,px,py)
    check('all four affine second derivatives vanish',all(S.diff(factored,u,v)==0 for u in coords for v in coords))
    check('affine coefficients retain all common terms',tuple(S.diff(factored,z) for z in coords)==(cd,cg,wx,wy))
    check('zero axis mass cancels the entire baseline exactly',S.expand(factored.subs({wx:0,wy:0})-d*support)==0)
    check('zero mass can leave negative distance coefficient',max(F(1),F(2))+max(F(-10),F(-20))==-8)
    check('negative support maximizes at minimum distance',max(-8*F(1),-8*F(3))==-8)
    theta=S.symbols('t0:4');coef=S.symbols('c0:5')
    vertices=tuple(product((0,1),repeat=4))
    weights=tuple(S.prod(t if side else 1-t for t,side in zip(theta,v)) for v in vertices)
    check('all sixteen barycentric weights partition unity',S.expand(sum(weights)-1)==0)
    for j in range(4):
        check('barycentric coordinate reproduction '+str(j),S.expand(sum(w*v[j] for w,v in zip(weights,vertices))-theta[j])==0)
    affine=coef[0]+sum(c*t for c,t in zip(coef[1:],theta))
    interpolation=sum(w*(coef[0]+sum(c*side for c,side in zip(coef[1:],v))) for w,v in zip(weights,vertices))
    check('whole affine rectangle equals complete corner interpolation',S.expand(interpolation-affine)==0)
    check('missing unique maximizing corner is unsafe',max(4-sum(v) for v in vertices)==4 and max(4-sum(v) for v in vertices if any(v))==3)
    check('center is not an upper bound for a nonconstant affine map',F(4)-4*F(1,2)<4)
    check('maximizing distance endpoint may change with common nonlinear coordinate',max(F(1)*(-1),F(3)*(-1))==-1 and max(F(1)*1,F(3)*1)==3)
    # Generic example from note: every endpoint below is unrelated to optics.
    q=S.symbols('q',positive=True)
    reduced=px+(d-2*g)*q
    check('generic correlated support collection',S.expand(px-(d+2*g)*q+2*d*q-reduced)==0)
    corner_maxima=[]
    for dd,gg,pp in product((F(2),F(3)),(F(0),F(1)),(F(-1),F(1))):
        corner_maxima.append(max(pp+(dd-2*gg)*F(1),pp+(dd-2*gg)*F(2)))
    exact=max(corner_maxima)
    # Natural interval upper of baseline plus maximum term: -1+12=11.
    naive=(F(1)-(F(2)+2*F(0))*F(1))+2*F(3)*F(2)
    check('generic exact complete-corner support upper is seven',exact==7)
    check('separate interval baseline support upper is eleven',naive==11>exact)
    check('generic improvement factor strictly exceeds one',naive/exact==F(11,7)>1)
    # Common q must not become unrelated copies in proof of exact equality.
    check('independent nonlinear copies lose correlation',max(-a+b for a,b in product((F(0),F(1)),repeat=2))==1 and max(-a+a for a in (F(0),F(1)))==0)
    # A general feature does not share the required d factor.
    check('generic shifted feature invalidates source-specific formula',max(F(2)+1,2*(F(2)+1))!=F(2)*max(F(1),F(2)))
    # Support exclusion is one-sided; no new feasibility or physical claim.
    check('zero- and signed-gain arguments need no division by feature',max(F(0),F(0))==0 and max(F(-3),F(-6))==-3)
    metadata_path=ROOT/'tmp/common_baseline_affine_research_v18_2026_09_27/source_index.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
    pdf=ROOT/'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.pdf'
    txt=pdf.with_suffix('.txt')
    check('retrieved primary PDF hash bound',sha256(pdf.read_bytes()).hexdigest()==metadata['pdf_sha256'])
    check('retrieved primary text hash bound',sha256(txt.read_bytes()).hexdigest()==metadata['text_sha256'])
    paths=('paper/COMMON_BASELINE_AFFINE_RESEARCH_V18_2026_09_27.md',
        'experiments/common_baseline_affine_research_v18_2026_09_27.py',
        'paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md','paper/REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md',
        'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md',
        'tmp/pdfs/seven_degree_2026_09_27/monotone_primer.txt',
        'tmp/common_baseline_affine_research_v18_2026_09_27/source_index.json',
        'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.pdf',
        'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        exact_scalar_homogeneity_comparisons=scalar,affine_corner_count=16,
        required_source_feature_form='x_kaj=d*xi_kaj(q), d>0',
        actual_source_affine_support_identity_proved=True,source_corner_compiler_implemented=False,
        generic_separate_interval_upper='11',generic_complete_corner_upper='7',
        primary_author_full_text_url=metadata['url'],
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/common_baseline_affine_research_v18.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),homogeneity_checks=scalar)))


if __name__=='__main__':main()
