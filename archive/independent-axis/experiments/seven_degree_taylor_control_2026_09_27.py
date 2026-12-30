"""Free derivative identities and rational majorants; no optical evaluations."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sympy as sp

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_smoothness_control.json'


def main():
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    # Derivatives are formal free expressions, never assigned physical values.
    x,n,h=sp.symbols('x n h',real=True)
    B=sp.sqrt(n*n-x*x);chi=sp.sqrt(1-h*h)
    expected={(x,):-x/B,(n,):n/B,(x,x):-n*n/B**3,
              (x,n):x*n/B**3,(n,n):-x*x/B**3}
    for variables,target in expected.items():
        check('formal glass-root derivative '+str(variables),sp.simplify(sp.diff(B,*variables)-target)==0)
    check('formal normalized-root first derivative',sp.simplify(sp.diff(chi,h)+h/chi)==0)
    check('formal normalized-root second derivative',sp.simplify(sp.diff(chi,h,2)+1/chi**3)==0)
    t=sp.symbols('t',positive=True)
    check('formal reciprocal second derivative',sp.diff(1/t,t,2)==2/t**3)

    X,S,N=F(3,4),F(1,8),F(29,16)
    check('glass root uniformly exceeds one',F(13,10)**2-X**2>1)
    check('positive normal cosine exceeds seven eighths',1-S*S>F(7,8)**2)
    H=X+S*N
    check('tangent upper fraction',H==F(125,128))
    check('normalized radical exceeds one fifth',1-H*H==F(759,16384) and 1-H*H>F(1,25))
    check('vertical lower expression',F(7,8)*F(1,5)-S==F(1,20))
    check('normalized reverse factor lower expression',F(7,8)-S*X==F(25,32))
    check('transfer denominator lower expression',F(1,20)*F(25,32)==F(5,128))
    check('internal intersection lower expression',1-S*X==F(29,32))
    grad=(1+S*X,S*X+N,S*N)
    matrix=((S*N*N,S+X,S*X*N),(S+X,F(1),N),(S*X*N,N,S*X*X))
    check('gradient bound entries',grad==(F(35,32),F(61,32),F(29,128)))
    check('Hessian bound entries',matrix==((F(841,2048),F(7,8),F(87,512)),
          (F(7,8),F(1),F(29,16)),(F(87,512),F(29,16),F(9,128))))
    Lh=sum(grad);Mh=sum(map(sum,matrix))
    check('gradient sum',Lh==F(413,128))
    check('Hessian absolute entry sum',Mh==F(14737,2048))
    Lu=1+F(13,8)*Lh;Lv=1+F(41,8)*Lh
    Mu=1+F(41,4)*Lh+F(125,8)*Lh*Lh+F(13,8)*Mh
    Mv=1+F(13,4)*Lh+125*Lh*Lh+F(41,8)*Mh
    check('u gradient chain bound',Lu==F(6393,1024))
    check('v gradient chain bound',Lv==F(17957,1024))
    check('u Hessian chain fraction',Mu==F(27319693,131072))
    check('v Hessian chain fraction',Mv==F(11056767,8192))
    check('u rational majorant',Mu<209)
    check('v rational majorant',Mv<1350)
    check('Taylor half-factor for u',Mu/2<F(209,2))
    check('Taylor half-factor for v',Mv/2<675)
    # The same chain rule follows as a coefficient identity, not sampled rays.
    fp,fpp,gp,gpp=sp.symbols('fp fpp gp gpp')
    z=sp.symbols('z');f=sp.Function('f');g=sp.Function('g')
    derivative=sp.diff(f(g(z)),z,2)
    chain=f(g(z)).diff(g(z),2)*sp.diff(g(z),z)**2+sp.diff(f(g(z)),g(z))*sp.diff(g(z),z,2)
    check('formal second-order composition rule',sp.simplify(derivative-chain)==0)
    a=sp.Function('a');b=sp.Function('b')
    check('formal product second derivative',sp.simplify(sp.diff(a(z)*b(z),z,2)-
        (sp.diff(a(z),z,2)*b(z)+2*sp.diff(a(z),z)*sp.diff(b(z),z)+a(z)*sp.diff(b(z),z,2)))==0)
    paths=('paper/SEVEN_DEGREE_TAYLOR_RESEARCH_2026_09_27.md',
           'experiments/seven_degree_taylor_control_2026_09_27.py',
           'tmp/pdfs/global_inversion_2026_09_27/xnewton_2012.txt',
           'tmp/pdfs/global_inversion_2026_09_27/centered_2024.txt',
           'experiments/results/universal_attack_2026_09_27/research/1610.05862v2.txt')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        rational_bounds={k:str(v) for k,v in dict(Lh=Lh,Mh=Mh,Lu=Lu,Lv=Lv,Mu=Mu,Mv=Mv).items()},
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        optical_values=0,optical_records=0,optical_states=0,optical_forward_calls=0,
        whole14_coefficient_bounds_computed=False,inverse_criterion_verified=False)
    OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','check_count':len(checks)}))


if __name__=='__main__':main()
