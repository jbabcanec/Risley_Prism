"""Independent exact support audit on abstract bands; no optical evaluation."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations,permutations
from pathlib import Path
import hashlib
import json
import random
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import cofactor_support_2026_09_27 as support
from risley_lattice import cofactor_expression_2026_09_27 as expression
from risley_lattice.center_expression_arithmetic_2026_09_27 import ExpressionBuilder
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice import center_extension_compiler_2026_09_27 as optical

Z=((F(50),F(200)),(F(2),F(15)),(F(-5),F(5)),(F(-5),F(5)))


def det(M):
    result=F(0);n=len(M)
    for order in permutations(range(n)):
        term=F((-1)**sum(order[i]>order[j] for i in range(n) for j in range(i+1,n)))
        for i,j in enumerate(order):term*=M[i][j]
        result+=term
    return result


def rank(M):
    for size in range(min(len(M),4),0,-1):
        if any(det(tuple(tuple(M[i][j] for j in cols) for i in rows)) for rows in combinations(range(len(M)),size) for cols in combinations(range(4),size)):return size
    return 0


def augment(A,b,e,Z):
    I=tuple(tuple(F(i==j) for j in range(4)) for i in range(4))
    return tuple(A)+I,tuple(b)+tuple((lo+hi)/2 for lo,hi in Z),tuple(e)+tuple((hi-lo)/2 for lo,hi in Z)


def reference_certificate(A,b,e,Z,indices):
    B,d,r=augment(A,b,e,Z)
    v=tuple(F((-1)**i)*det(tuple(B[indices[j]] for j in range(5) if j!=i)) for i in range(5))
    C=sum(w*d[i] for i,w in zip(indices,v));E=sum(abs(w)*r[i] for i,w in zip(indices,v))
    return v,C,E


def main():
    checks=[];direction_checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
        return False
    forbidden=AssertionError('No optical graph/state/record/expression/contraction permitted')
    original_null=support._null_direction
    def checked_direction(rows):
        v=original_null(rows)
        if v is not None:
            valid=all(sum(a*x for a,x in zip(row,v))==0 for row in rows) and min(v)<0<max(v)
            if not valid:raise AssertionError('Independent nullspace replay failed')
            direction_checks.append(True)
        return v
    with ExitStack() as stack:
        for owner,names in ((ReducedTransferGraph,('__init__','evaluate','observation_constraints','witness_from_theta','output')),
                            (PolynomialContractorNetwork,('contract',)),
                            (optical,('compile_center_extension','enclose_extension_coefficients','verify_extension_enclosure','evaluate_dag'))):
            for name in names:stack.enter_context(patch.object(owner,name,side_effect=forbidden))
        stack.enter_context(patch.object(support,'_null_direction',side_effect=checked_direction))
        midpoint=tuple((lo+hi)/2 for lo,hi in Z);radii=tuple((hi-lo)/2 for lo,hi in Z)
        rng=random.Random(270926)
        random_cases=[]
        for k,m in enumerate((6,8,10,12)):
            A=tuple(tuple(F(rng.randrange(-4,5),j+1) for j in range(4)) for _ in range(m))
            lam=tuple(F((-1)**i*(1+i%3)) for i in range(m));eta=tuple(F(i+1,19) for i in range(m))
            h=tuple(sum(w*row[j] for w,row in zip(lam,A)) for j in range(4))
            mass=sum(abs(w) for w in lam);delta=1+sum(abs(x)*r for x,r in zip(h,radii))/mass
            b=tuple(sum(a*z for a,z in zip(row,midpoint))+(1 if w>0 else -1)*(e+delta) for row,w,e in zip(A,lam,eta))
            answer=support.compress_separator(A,b,eta,Z,lam,prefer_optical_padding=bool(k%2))
            B,d,r=augment(A,b,eta,Z);initial=lam+tuple(-x for x in h)
            circuit=answer['circuit_support'];weights=answer['circuit_weights'];cert=answer['separator']
            check('dense case has the independently prescribed positive initial margin '+str(k),answer['initial_margin']==mass)
            check('dense augmented initial vector is an exact left kernel '+str(k),all(sum(w*row[j] for w,row in zip(initial,B))==0 for j in range(4)))
            check('compression preserves signs and total absolute mass '+str(k),all(w*initial[i]>0 for i,w in zip(circuit,weights)) and sum(abs(w) for w in weights)==sum(abs(w) for w in initial))
            check('compression preserves left kernel and separation '+str(k),all(sum(w*B[i][j] for i,w in zip(circuit,weights))==0 for j in range(4)) and answer['circuit_margin']>=mass)
            check('independent minors establish final circuit rank '+str(k),len(circuit)<=5 and rank(tuple(B[i] for i in circuit))==len(circuit)-1)
            ref=reference_certificate(A,b,eta,Z,cert['support'])
            check('final cofactors independently reconstructed '+str(k),(cert['cofactors'],cert['center_combination'],cert['radius_combination'])==ref and abs(ref[1])>ref[2])
            check('padding rows have exact zero weights '+str(k),all(v==0 for i,v in zip(cert['support'],cert['cofactors']) if i not in circuit))
            check('final certificate freshly verifies actual dense bands '+str(k),support.verify_cofactor_separator(A,b,eta,Z,cert))
            random_cases.append((A,b,eta,lam,answer))
        check('every inspected compression direction satisfies the actual normalized kernel',bool(direction_checks) and all(direction_checks))

        # A fully four-dimensional minimax LP with an independently known value.
        w=(1,2,3,4);eta=(F(1,100),F(2,100),F(3,100),F(4,100),F(1,20))
        A=tuple(tuple(F(int(i==j),1)/radii[j] for j in range(4)) for i in range(4))+(tuple(F(a)/r for a,r in zip(w,radii)),)
        b=tuple(midpoint[j]/radii[j] for j in range(4))+(sum(F(a)*z/r for a,z,r in zip(w,midpoint,radii))+1,)
        optimum=(1-eta[4]-sum(F(a)*e for a,e in zip(w,eta[:4])))/(1+sum(w))
        proposed=support.propose_support(A,b,eta,Z,prefer_optical_padding=True)
        check('all four free affine coordinates have analytic minimax excess 13/220',optimum==F(13,220) and proposed['verified_lp_lower']==proposed['verified_lp_upper']==optimum)
        primal=proposed['lp_certificate']['primal'];mu=proposed['lp_certificate']['multipliers']
        check('LP primal independently satisfies native box and all signed bands',all(lo<=z<=hi for z,(lo,hi) in zip(primal[:4],Z)) and primal[4]>=0 and all(abs(sum(a*z for a,z in zip(row,primal[:4]))-bb)<=ee+primal[4] for row,bb,ee in zip(A,b,eta)))
        # Reconstruct the exact residual-corrected dual directly, without _lp/_dual_lower.
        lam=tuple(mu[2*i+1]-mu[2*i] for i in range(len(A)))
        h=tuple(sum(lam[i]*A[i][j] for i in range(len(A))) for j in range(4))
        rho_cap=max([F(0)]+[sign*(sum(a*lo for a,(lo,hi) in zip(row,Z))-bb)-ee for row,bb,ee in zip(A,b,eta) for sign in (1,-1)])
        rowpart=sum(lam[i]*b[i]-eta[i]*(mu[2*i]+mu[2*i+1]) for i in range(len(A)))
        boxpart=-sum(max(hh*lo,hh*hi) for hh,(lo,hi) in zip(h,Z))
        raw=rowpart+boxpart+rho_cap*min(F(0),1-sum(mu))
        G=sum(lam[i]*b[i]-eta[i]*abs(lam[i]) for i in range(len(A)))+boxpart
        check('dual lower independently reconstructed on actual full box',max(F(0),raw)==proposed['verified_lp_lower'])
        check('augmented separator dominates corrected dual exactly',G>=raw and G==proposed['compression']['initial_margin'])
        check('LP multipliers are nonnegative and final support verifies',all(v>=0 for v in mu) and support.verify_cofactor_separator(A,b,eta,Z,proposed['compression']['separator']))
        for budget in (0,1,4):
            partial=support.propose_support(A,b,eta,Z,max_pivots=budget)
            check('bounded LP proposal retains honest status '+str(budget),partial['verified_lp_lower']<=optimum<=partial['verified_lp_upper'] and (partial['status']=='unresolved' or support.verify_cofactor_separator(A,b,eta,Z,partial['compression']['separator'])))
        forged=deepcopy(proposed['lp_certificate']);forged['multipliers']=(F(0),)*len(mu);forged['lower']=F(999);forged['termination']='optimal'
        with patch.object(support,'_simplex',return_value=forged):
            fake=support.propose_support(A,b,eta,Z)
        check('reported optimizer lower and status never replace actual dual replay',fake['verified_lp_lower']==0 and fake['status']=='unresolved' and fake['compression'] is None)
        forged=deepcopy(proposed['lp_certificate']);forged['primal']=(0,0,0,0,0)
        with patch.object(support,'_simplex',return_value=forged):
            check('foreign infeasible primal is rejected on actual rows and bounds',rejects(lambda:support.propose_support(A,b,eta,Z)))

        # Point support extraction followed by a separate generic whole-cell replay.
        builder=ExpressionBuilder();x=builder.input('q')
        AA=((1,0,1,0),(x,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1));bb=(-125,-125*x-F(17,2),0,-F(17,2),0)
        out={};row_names=[]
        for i in range(5):
            bn=f'b{i}';an=tuple(f'a{i}:{j}' for j in range(4));out[bn]=bb[i]
            for name,v in zip(an,AA[i]):out[name]=v
            row_names.append((bn,an))
        dag=builder.freeze(out);y=(0,1,0,0,0);allowance=(F(1,8),)*5
        A0=((1,0,1,0),(0,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1));b0=(125,F(19,2),0,F(17,2),0)
        preferred=support.propose_support(A0,b0,allowance,Z,prefer_optical_padding=True)
        selected=preferred['compression']['separator']['support']
        check('optional optical padding selects all five abstract observation rows',selected==tuple(range(5)))
        whole=expression.evaluate_cofactor_program(dag,{'q':(-1,1)},row_names,y,allowance,Z,selected)
        check('separate whole-box compilation certifies the proposed circuit',whole['verdict']=='excluded' and whole['positive_surplus'][0]==F(1,4))
        check('proposal itself still requires whole-cell source replay',preferred['whole_cell_source_reverification_required'] and preferred['compression']['separator']['exact_rational_point_only'])

        singleton=((F(125),F(125)),)+Z[1:]
        one=support.propose_support(((1,0,0,0),),(126,),(0,),singleton)
        check('singleton prior carries zero radius without division',one['verified_lp_lower']==1 and one['compression']['separator']['affine_bounds']==singleton)
        boundary=support.cofactor_separator(((0,0,0,0),),(1,),(1,),Z,tuple(range(5)))
        check('zero violation margin remains unresolved',boundary['violation_margin']==0 and boundary['status']=='unresolved')
        flat=support.cofactor_separator(((0,0,0,0),)*5,(1,)*5,(0,)*5,Z,tuple(range(5)))
        check('rank-zero selected support is vacuous despite incompatible other circuits',flat['cofactors']==(0,)*5 and flat['status']=='unresolved')
        A,b,eta,lam,ans=random_cases[-1];cert=ans['separator']
        limited=support.compress_separator(A,b,eta,Z,lam,max_eliminations=0)
        check('compression resource exhaustion yields no final support',limited['status']=='unresolved' and limited['separator'] is None)
        limited=support.compress_separator(A,b,eta,Z,lam,max_rational_bits=1)
        check('bit exhaustion yields no final support',limited['status']=='unresolved' and limited['separator'] is None)
        check('zero supplied weights cannot infer feasibility',support.compress_separator(A,b,eta,Z,(0,)*len(A))['status']=='unresolved')
        for label,key,value in (('cofactors','cofactors',(1,)*5),('margin','violation_margin',999),('existence','physical_existence_proved',True),('regional scope','whole_cell_source_reverification_required',False)):
            changed=deepcopy(cert);changed[key]=value
            check('forged final certificate rejected '+label,not support.verify_cofactor_separator(A,b,eta,Z,changed))
        index=next(i for i,v in zip(cert['support'],cert['cofactors']) if i<len(A) and v)
        foreign=list(b);foreign[index]+=1
        check('foreign selected band center rejected',not support.verify_cofactor_separator(A,foreign,eta,Z,cert))
        foreign_eta=list(eta);foreign_eta[index]+=1
        check('foreign effective noise radius rejected',not support.verify_cofactor_separator(A,b,foreign_eta,Z,cert))
        check('foreign prior box rejected',not support.verify_cofactor_separator(A,b,eta,((49,200),)+Z[1:],cert))
        check('invalid nonboolean padding heuristic rejected',rejects(lambda:support.propose_support(A,b,eta,Z,prefer_optical_padding=1)))
        check('negative effective allowance rejected',rejects(lambda:support.propose_support(((0,0,0,0),),(1,),(-1,),Z)))

    sources=('risley_lattice/cofactor_support_2026_09_27.py','risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py','paper/COFACTOR_SUPPORT_2026_09_27.md',
        'paper/COFACTOR_SUPPORT_INDEPENDENT_AUDIT_2026_09_27.md','experiments/cofactor_support_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,normalized_kernel_directions_independently_checked=len(direction_checks),
        random_dense_cases=len(random_cases),four_free_coordinate_analytic_profile='13/220',
        proposed_generic_whole_interval_surplus='1/4',optical_graphs_constructed=0,optical_records_instantiated=0,
        optical_states_evaluated=0,optical_expression_programs_evaluated=0,optical_forward_calls=0,optical_contractor_visits=0,
        physical_existence_claimed=False,source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_support_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent support checks;',len(direction_checks),'exact normalized-kernel direction checks')


if __name__=='__main__':main()
