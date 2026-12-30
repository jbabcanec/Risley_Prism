"""Independent triangular theorem audit: free algebra and generic scalars only."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]


def clip(x,lo,hi):
    return min(hi,max(lo,x))


def scalar_bisection(function,target,lo,hi,steps,width,skew,known_clipped=None):
    """Independent generic midpoint oracle; no endpoint function queries."""
    calls=0
    for j in range(steps):
        mid=(lo+hi)/2
        val=function(mid)
        lower=val-skew*width;upper=lower+width
        assert lower<=val<=upper and upper-lower==width
        calls+=1
        if target<lower:hi=mid
        elif target>upper:lo=mid
        else:return mid,calls,'ambiguous'
        if known_clipped is not None:
            assert lo<=known_clipped<=hi
    return (lo+hi)/2,calls,'halvings'


def main():
    checks=[]
    def check(label,condition):
        assert condition,label
        checks.append(label)
    def zero(label,value):check(label,s.simplify(value)==0)

    # Exact rotor-only identities: never instantiate an optical map or record.
    rates=(s.Rational(5,8),s.Rational(5,4),s.Rational(5,2))
    r=s.sqrt(2)/2;h=s.sqrt(2-s.sqrt(2))/2;q=s.sqrt(2+s.sqrt(2))/2
    declared={0:(0,0,0),8:(1,0,0),4:(r,1,0),2:(h,r,1)}
    for k,row in declared.items():
        for j,rate in enumerate(rates):
            zero('Y exact rotor identity '+str(k)+','+str(j),
                 s.sin(2*s.pi*rate*s.Rational(k,20))-row[j])
    for j,expected in enumerate((q,r,0)):
        zero('X exact rotor identity 2,'+str(j),s.cos(2*s.pi*rates[j]/10)-expected)
    check('r<3/4 by rational squares',F(1,2)<F(3,4)**2)
    check('h<2/5 by nested radical comparison',F(34,25)**2<2)
    zero('q<1 follows exact q square',q*q-(2+s.sqrt(2))/4)

    # Original flat source propagation, including initial6 and final d.
    p,t,a,B1,B2,B3,g,d=s.symbols('p t a B1 B2 B3 g d')
    position=p+6*t
    for root,air in ((B1,g),(B2,g),(B3,d)):
        position=position+3*a/root+air*t
    zero('full flat offset includes both source6 and final d',
         position-p-((6+2*g+d)*t+3*a*(1/B1+1/B2+1/B3)))
    check('canonical source distance read-only declaration',
          'source_distance: float = 6.0' in (ROOT/'reverse_problem_v2/core.py').read_text(encoding='utf8'))
    check('canonical reduced output retains initial6 beam term',
          'native[16+axis]+6*beam' in (ROOT/'risley_lattice/reduced_transfer_graph.py').read_text(encoding='utf8'))

    # Clipped-root invariant under skewed enclosures, including exact boundaries.
    fixtures=((lambda x:2*x+x**3,F(2)),(lambda x:F(7,3)*x-F(5,11),F(2)))
    scalar_cases=0;ambiguous=0;outside=0
    for fi,(f,m) in enumerate(fixtures):
        for root in (F(-1),F(-23,31),F(0),F(17,29),F(1)):
            for steps in (0,1,7,13):
                for width,skew in ((F(0),F(0)),(F(1,32),F(1)),(F(1,8192),F(1,3))):
                    target=f(root)
                    answer,calls,mode=scalar_bisection(f,target,F(-1),F(1),steps,width,skew,root)
                    bound=max(F(1,2**steps),width/m)
                    assert abs(answer-root)<=bound and calls<=steps
                    scalar_cases+=1;ambiguous+=mode=='ambiguous'
        for side in (-1,1):
            root=F(side);target=f(root)+side*F(3,7)
            answer,calls,_=scalar_bisection(f,target,F(-1),F(1),12,F(1,64),F(2,3),root)
            assert abs(answer-root)<=max(F(1,2**12),F(1,64)/m) and calls<=12
            outside+=1
        check('generic scalar lower-slope and clipping cases '+str(fi),True)
    check('both uncertainty exits and retained-half exits exercised',ambiguous>0 and outside==4)

    # Free perturbed triangular systems, intentionally unrelated to the optics.
    f=lambda x:2*x+x**3
    rr=F(3,5);hh=F(2,7);qq=F(4,5);bj=F(1,256);query_width=F(1,8192)
    coordinate_rounding=F(1,32768)
    generic_cases=(
        ((F(-3,4),F(2,3),F(1,5)),F(7,4),F(-5,4),F(1,64),F(1,128),(F(1,32),-F(1,16),F(1,8)),F(1,17)),
        ((F(1),F(-1),F(1)),F(2),F(-2),F(1,4),F(1,4),(F(4),F(-3),F(2)),F(-2)),
        ((F(-1),F(1),F(-1)),F(-2),F(2),-F(1,4),-F(1,4),(F(-4),F(3),F(-2)),F(2)),
        ((F(0),F(0),F(0)),F(0),F(0),F(0),F(0),(F(0),F(0),F(0)),F(0)))
    clipped_stages=0
    for ci,(truth,source,other_source,noise0,offset_error,noises,noisex) in enumerate(generic_cases):
        phat=clip(source+noise0+offset_error,F(-2),F(2))
        ep=abs(phat-source)
        targets=(3*source+f(truth[0])+noises[0],
                 3*source+4*rr*truth[0]+f(truth[1])+noises[1],
                 3*source+4*hh*truth[0]+5*rr*truth[1]+f(truth[2])+noises[2])
        approx=[];bounds=[]
        for j,target in enumerate(targets):
            previous=F(0) if j==0 else 4*(rr if j==1 else hh)*approx[0]
            if j==2:previous+=5*rr*approx[1]
            fj=lambda x:3*phat+previous+f(x)
            clipped_stages+=target<fj(F(-1)) or target>fj(F(1))
            val,calls,_=scalar_bisection(fj,target,F(-1),F(1),8,query_width,F(3,7))
            val=clip(val+(-1)**j*coordinate_rounding,F(-1),F(1))
            error_budget=abs(noises[j])+3*ep
            if j>0:error_budget+=4*(rr if j==1 else hh)*bounds[0]
            if j==2:error_budget+=5*rr*bounds[1]
            bound=min(F(2),bj+coordinate_rounding+error_budget/2)
            approx.append(val);bounds.append(bound)
            check('generic noisy/source-approximate triangular stage '+str(ci)+','+str(j),
                  abs(val-truth[j])<=bound and calls<=8)
        targetx=other_source*(2+truth[0]**2)+4*qq*truth[0]+5*rr*truth[1]+noisex
        exact_affine=(targetx-4*qq*approx[0]-5*rr*approx[1])/(2+approx[0]**2)
        arithmetic_error=F(1,2048)
        other_hat=clip(exact_affine+arithmetic_error,F(-2),F(2))
        source_bound=min(F(4),arithmetic_error+(abs(noisex)+8*bounds[0]+3*bounds[1])/2)
        check('generic final affine quotient with arithmetic error '+str(ci),
              abs(other_hat-other_source)<=source_bound)
    check('perturbed intermediate targets outside image retained',clipped_stages>0)

    # Independently reconstruct canonical conservative error constants.
    C2=1+F(400,3)*49*F(3,4)
    C3=1+F(400,3)*(49*F(2,5)+44*F(3,4)*C2)
    X=F(8,3)*200*(49+44*F(3,4)*C2)
    degree=F(2000,33)
    check('second error coefficient',C2==4901)
    check('third error coefficient',C3==F(64701043,3))
    check('last source coefficient omits third wedge',X==F(1600,3)*(49+33*4901))
    check('degree conversion factor',F(180,3)/F(99,100)==degree)
    b0=F(1,8*2**38);delta=F(1,2**60);B=b0+9*delta
    check('native minimum slope',F(3)*50/400==F(3,8))
    check('source amplification below8',F(1331,512)/F(3,8)<8)
    for label,coeff in (('wedge1',F(1)),('wedge2',C2),('wedge3',C3)):
        check('J38 exact accuracy '+label,degree*coeff*b0<F(1,1000))
        check('J38 finite arithmetic plus conversion '+label,degree*coeff*B+delta<F(1,1000))
    check('J38 exact final source accuracy',X*b0<F(1,1000))
    check('J38 finite arithmetic final source accuracy',delta+X*B<F(1,1000))
    check('J38 first source accuracy',delta<F(1,1000))
    check('J38 query count',3*38==114)
    width40=F(1,8*2**40)+F(2035,192)*delta
    check('J40 factor includes returned-coordinate rounding',1+F(1,1)/F(3,8)+F(1331,512)/F(3,8)==F(2035,192))
    check('J40 finite scalar and source margins',degree*C3*width40+delta<F(1,1000)
          and delta+X*width40<F(1,1000))
    check('per-axis RMS individual selected-row allowance',F(200)<15**2)

    author_report_path='experiments/results/universal_attack_2026_09_27/seven_degree_triangular_readout.json'
    author_report=json.loads((ROOT/author_report_path).read_text(encoding='utf8'))
    check('final author report binds current source files and J40 contract',
          author_report['status']=='PASS'
          and author_report['finite_arithmetic_halvings']==40
          and author_report['finite_arithmetic_common_error_coefficient']=='2035/192'
          and all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
                  for path,digest in author_report['sources'].items()))

    files=['paper/SEVEN_DEGREE_TRIANGULAR_READOUT_2026_09_27.md',
           'experiments/seven_degree_triangular_readout_2026_09_27.py',
           'paper/SEVEN_DEGREE_TRIANGULAR_READOUT_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/seven_degree_triangular_readout_independent_audit_2026_09_27.py',
           'reverse_problem_v2/core.py','risley_lattice/reduced_transfer_graph.py',author_report_path]
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        generic_scalar_cases=scalar_cases,generic_outside_image_cases=outside,
        generic_perturbed_triangular_cases=len(generic_cases),generic_clipped_stages=clipped_stages,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,optical_inverse_iterations=0,
        scope='Rotor identities, free propagation algebra and independent generic scalar/triangular functions only.')
    path=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_triangular_readout_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','check_count','generic_scalar_cases','generic_clipped_stages')}))


if __name__=='__main__':main()
