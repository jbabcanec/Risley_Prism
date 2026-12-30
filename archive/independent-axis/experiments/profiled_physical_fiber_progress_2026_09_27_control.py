"""Profile value and scalar gates on free affine algebra; no optical values."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.affine_compatibility_lp import certify_affine_minimax


def main():
    checks=[]
    def check(name,result):
        assert result,name
        checks.append(name)
    nonlinear=tuple(i for i in range(18) if i not in (12,13,16,17))
    check('four coordinates profiled and fourteen retained',nonlinear==tuple(range(12))+(14,15))
    box=((F(50),F(200)),(F(2),F(15)),(-F(5),F(5)),(-F(5),F(5)))
    center=tuple((a+b)/2 for a,b in box)
    radii=tuple((b-a)/2 for a,b in box)
    check('complete native affine box normalization',center==(F(125),F(17,2),F(0),F(0)) and
          radii==(F(75),F(13,2),F(5),F(5)))
    C14=8*300000000+6*F(11,2)+3*520000000+15*2600000000+200*350000000
    check('fixed-affine-coordinate Holder constant',C14==112960000033)
    check('profile constant fits prior full18 constant',C14<120000000000)
    check('dimension exponent after quarter-power refinement',4*len(nonlinear)==56 and 4*18==72)

    # These are abstract matrix/right-hand-side fixtures. They are not optical
    # coefficients, recorded samples, or assignments to physical graph states.
    def certify(A,b,point,dual):
        return certify_affine_minimax(A,b,box,point,dual,objective_gap_allowance=F(0))
    zero=certify(((0,0,0,0),(0,0,0,0)),(3,-2),center,(1,0))
    check('zero gain and zero matrix exact profile',zero['objective_lower']==zero['affine_residual_upper']==3)
    check('zero columns leave full affine box feasible',zero['box_feasible'] and zero['step']==center)
    singular=certify(((1,0,0,0),(1,0,0,0)),(100,150),center,(-F(1,2),F(1,2)))
    check('rank-one shared-distance profile exact',singular['objective_lower']==singular['affine_residual_upper']==25)
    dependent=certify(((1,1,0,0),(1,1,0,0)),(110,130),(F(223,2),F(17,2),0,0),(-F(1,2),F(1,2)))
    check('dependent geometry columns and nonunique fiber retained',
          dependent['objective_lower']==dependent['affine_residual_upper']==10)
    # argmin jumps from source +5 to -5 across q=0; value is 1-|q|.
    for power in (5,10,20):
        q=F(1,2**power)
        positive=certify(((0,0,q/5,0),),(1,),(125,F(17,2),5,0),(1,))
        negative=certify(((0,0,-q/5,0),),(1,),(125,F(17,2),-5,0),(1,))
        check('discontinuous minimizers preserve continuous profile '+str(power),
              positive['affine_residual_upper']==negative['affine_residual_upper']==1-q and
              positive['objective_gap_upper']==negative['objective_gap_upper']==0 and
              abs(positive['step'][2]-negative['step'][2])==10)
    q0=certify(((0,0,0,0),),(1,),center,(1,))
    check('rank-loss center profile remains well defined',q0['objective_lower']==q0['affine_residual_upper']==1)

    eta=F(1,1000);omega=F(1,100000);alpha=F(1,10**7);delta=F(1,10**6)
    boundary=eta+alpha+omega
    check('threshold equality is not an exclusion',not boundary-alpha-omega>eta)
    check('strict lower gate excludes algebraically',boundary+F(1,10**12)-alpha-omega>eta)
    check('whole-cell profile bracket orientation',
          max(F(0),boundary-alpha-omega)==eta and boundary+delta+alpha+omega>eta)
    gamma=omega+2*alpha+delta+F(1,10**12)
    minimum_lower=eta+gamma-alpha-delta
    check('strict gap condition implies certified cell rejection',minimum_lower-alpha-omega>eta)
    equal_gap=omega+2*alpha+delta
    check('gap equality retains boundary cell',eta+equal_gap-alpha-delta-alpha-omega==eta)
    center_surrogate_optimum=eta+omega+alpha
    proposal_upper=center_surrogate_optimum+delta
    check('compatible-cell center candidate bound',proposal_upper+alpha==eta+omega+2*alpha+delta)
    check('other admissible point candidate bound',proposal_upper+alpha+omega==eta+2*omega+2*alpha+delta)
    check('normalized arithmetic error example',sum((r*F(1,10**12) for r in radii),F(0))==F(183,2*10**12))
    # Dyadic r with a rational fourth root avoids unverified floating powers.
    radius=F(1,2**80);rquarter=F(1,2**20)
    check('exact rational spatial modulus allowance',rquarter**4==radius and C14*rquarter>0)
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        profiled_indices=[12,13,16,17],retained_nonlinear_indices=nonlinear,
        profile_holder_constant=str(C14),profile_holder_exponent='1/4',
        exact_affine_primal_dual_fixtures_only=True,optical_record_evaluations=0,
        optical_states_evaluated=0,optical_forward_calls=0,clipped_extension_evaluations=0,
        actual_optical_graph_contracted=False,source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ('paper/PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md',
             'experiments/profiled_physical_fiber_progress_2026_09_27_control.py',
             'risley_lattice/affine_compatibility_lp.py')})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_27/profiled_physical_fiber_progress.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'exact affine/scalar checks; no optical values')


if __name__=='__main__':
    main()
