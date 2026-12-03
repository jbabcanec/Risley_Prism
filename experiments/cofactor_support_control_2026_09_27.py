"""Abstract exact-band support extraction; no optical data or evaluations."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import cofactor_support_2026_09_27 as cofactor


def det_by_permutations(rows):
    n=len(rows);answer=F(0)
    for p in permutations(range(n)):
        parity=sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))
        product=F((-1)**parity)
        for i,j in enumerate(p):product*=rows[i][j]
        answer+=product
    return answer


def main():
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    def rejects(call):
        try:call()
        except (ValueError,TypeError,KeyError):return True
        return False
    Z=((50,200),(2,15),(-5,5),(-5,5))
    mid=(F(125),F(17,2),F(0),F(0))
    fixtures=(
        ('unequal-noise rank one',((1,0,0,0),(1,0,0,0)),(100,104),(1,0),F(3,2)),
        ('zero optical matrix',((0,0,0,0),),(1,),(0,),F(1)),
        ('native prior alone limits row',((1,0,0,0),),(500,),(1,),F(299)),
        ('source lower native bound',((0,0,1,0),),(-8,),(F(1,2),),F(5,2)),
        ('full five-row circuit',((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,1,1)),
         (125,F(17,2),0,0,F(287,2)),(0,)*5,F(2)),
    )
    for name,A,b,e,optimum in fixtures:
        result=cofactor.propose_support(A,b,e,Z)
        certificate=result['compression']['separator']
        check(name+': exact LP lower and upper agree',result['verified_lp_lower']==result['verified_lp_upper']==optimum)
        check(name+': violated support independently verifies',certificate['status']=='violated'
              and cofactor.verify_cofactor_separator(A,b,e,Z,certificate))
        check(name+': five augmented rows and all native priors retained',
              len(certificate['support'])==len(set(certificate['support']))==5
              and certificate['affine_bounds']==Z
              and certificate['prior_row_indices']==tuple(range(len(A),len(A)+4)))
        B=tuple(A)+tuple(tuple(int(i==j) for j in range(4)) for i in range(4))
        I=certificate['support']
        reference=tuple(F((-1)**r)*det_by_permutations([B[I[j]] for j in range(5) if j!=r]) for r in range(5))
        check(name+': cofactors match independent permutation determinants',certificate['cofactors']==reference)
        check(name+': exact left kernel identity',all(sum((v*B[i][j] for i,v in zip(I,reference)),F(0))==0 for j in range(4)))
        check(name+': augmented margin dominates corrected LP lower',result['compression']['initial_margin']>=result['verified_lp_lower'])
        reversed_I=(I[1],I[0])+I[2:]
        reversed_certificate=cofactor.cofactor_separator(A,b,e,Z,reversed_I)
        check(name+': support order changes orientation but not margin',
              reversed_certificate['center_combination']==-certificate['center_combination']
              and reversed_certificate['violation_margin']==certificate['violation_margin']
              and cofactor.verify_cofactor_separator(A,b,e,Z,reversed_certificate))
    A=((1,0,0,0),)*20;b=(100,)*10+(104,)*10;e=(0,)*20;weights=(-1,)*10+(1,)*10
    result=cofactor.compress_separator(A,b,e,Z,weights)
    check('twenty-row separator compresses without enumerating five-tuples',
          result['status']=='support_found' and result['eliminations']==18
          and result['no_combinatorial_support_enumeration'] is True)
    check('small circuit padded with independent identities',len(result['circuit_support'])==2
          and len(result['separator']['support'])==5)
    check('zero weights on padding rows are retained exactly',all(v==0 for i,v in
          zip(result['separator']['support'],result['separator']['cofactors']) if i not in result['circuit_support']))

    # Many mixed-rank rows, paired with opposite weights. Their affine columns
    # cancel exactly, while arbitrary deterministic row radii remain nonzero.
    dense_A=[];dense_b=[];dense_e=[];dense_w=[]
    for k in range(12):
        row=tuple(F((k+2*j)%7-3,j+1) for j in range(4))
        center=sum((a*z for a,z in zip(row,mid)),F(0))
        for sign in (-1,1):
            radius=F(k+1,13)
            dense_A.append(row);dense_b.append(center+sign*(radius+2))
            dense_e.append(radius);dense_w.append(F(sign))
    dense=cofactor.compress_separator(dense_A,dense_b,dense_e,Z,dense_w)
    check('dense sign-compatible compression succeeds',dense['status']=='support_found'
          and len(dense['circuit_support'])<=5 and 0<dense['eliminations']<=23)
    check('compression does not decrease normalized separator profit',dense['circuit_margin']>=dense['initial_margin']==48)
    check('circuit signs agree with supplied optical separator',all(
          w*dense_w[i]>0 for i,w in zip(dense['circuit_support'],dense['circuit_weights'])))
    check('final dense support verifies independently',cofactor.verify_cofactor_separator(
          dense_A,dense_b,dense_e,Z,dense['separator']))
    capped=cofactor.compress_separator(A,b,e,Z,weights,max_eliminations=0)
    check('compression cap retains unresolved status without a final support',
          capped['status']=='unresolved' and capped['reason']=='elimination_limit' and capped['separator'] is None)
    capped=cofactor.compress_separator(A,b,e,Z,weights,max_rational_bits=2)
    check('rational bit cap is unresolved',capped['status']=='unresolved' and capped['reason']=='rational_bit_limit')
    missing=cofactor.compress_separator(A,b,e,Z,(0,)*20)
    check('unverified supplied separator produces no conclusion',missing['status']=='unresolved'
          and missing['reason']=='supplied_weights_do_not_separate')
    feasible=cofactor.propose_support(((1,0,0,0),),(125,),(0,),Z)
    check('nonpositive LP lower is unresolved not an existence verdict',
          feasible['status']=='unresolved' and feasible['physical_existence_proved'] is False)
    no_lp=cofactor.propose_support(((1,0,0,0),(1,0,0,0)),(100,104),(0,0),Z,max_pivots=0)
    check('zero-pivot LP cannot invent a separator',no_lp['status']=='unresolved' and no_lp['compression'] is None)

    # Exact singleton priors still contribute identity rows with zero radius.
    singleton=((125,125),(2,15),(-5,5),(-5,5))
    exact=cofactor.propose_support(((1,0,0,0),),(126,),(0,),singleton)
    check('singleton prior is retained without zero-width division',
          exact['status']=='support_found' and exact['verified_lp_lower']==1
          and exact['compression']['separator']['affine_bounds']==singleton)
    zero_support=cofactor.cofactor_separator(((0,0,0,0),)*5,(0,)*5,(0,)*5,Z,tuple(range(5)))
    check('rank-zero five-row support is vacuous not feasible',zero_support['cofactors']==(0,)*5
          and zero_support['status']=='unresolved')
    proof=result['separator']
    for key,value in (('violation_margin',F(999)),('cofactors',(F(1),)*5),
                      ('physical_existence_proved',True),('determinant_division_used',True)):
        bad=deepcopy(proof);bad[key]=value
        check('corrupted final '+key+' rejected',not cofactor.verify_cofactor_separator(A,b,e,Z,bad))
    altered_b=list(b);altered_b[proof['support'][0]]+=1
    check('actual selected target mismatch rejected',not cofactor.verify_cofactor_separator(A,altered_b,e,Z,proof))
    check('actual native box mismatch rejected',not cofactor.verify_cofactor_separator(A,b,e,((49,200),)+Z[1:],proof))
    check('duplicate selected rows rejected',rejects(lambda:cofactor.cofactor_separator(A,b,e,Z,(0,0,1,2,3))))
    check('boolean selected row rejected',rejects(lambda:cofactor.cofactor_separator(A,b,e,Z,(False,1,2,3,4))))
    check('negative deterministic radius rejected',rejects(lambda:cofactor.propose_support(((0,0,0,0),),(1,),(-1,),Z)))

    sept_A=((1,0,1,0),(0,1,1,0),(0,0,1,0),(0,1,0,1),(0,0,0,1))
    sept_b=(125,F(19,2),0,F(17,2),0);sept_e=(F(1,8),)*5
    default=cofactor.propose_support(sept_A,sept_b,sept_e,Z)
    preferred=cofactor.propose_support(sept_A,sept_b,sept_e,Z,prefer_optical_padding=True)
    check('default padding retains original identity-first behavior',
          default['compression']['separator']['support']==(1,2,3,4,5))
    check('optional optical-first padding selects complete correlated five rows',
          preferred['compression']['separator']['support']==tuple(range(5))
          and cofactor.verify_cofactor_separator(sept_A,sept_b,sept_e,Z,preferred['compression']['separator']))
    fallback=cofactor.propose_support(((0,0,0,0),),(1,),(0,),Z,prefer_optical_padding=True)
    check('optical preference retains guaranteed native identity fallback',
          fallback['status']=='support_found' and fallback['compression']['separator']['support']==tuple(range(5)))
    check('padding mode requires a Boolean',rejects(lambda:cofactor.propose_support(
          ((0,0,0,0),),(1,),(0,),Z,prefer_optical_padding=1)))

    sources=('risley_lattice/cofactor_support_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py',
        'paper/COFACTOR_SUPPORT_2026_09_27.md',
        'experiments/cofactor_support_control_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        dense_compression_eliminations=dense['eliminations'],
        rank_one_compression_eliminations=result['eliminations'],
        all_fixtures_are_abstract_rational_bands=True,
        optical_records=0,optical_points=0,optical_forward_calls=0,
        whole_cell_exclusions_claimed=False,physical_existence_claimed=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
            for p in sources if (ROOT/p).exists()})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_support_control.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'cofactor support checks; abstract rational bands only')


if __name__=='__main__':main()
