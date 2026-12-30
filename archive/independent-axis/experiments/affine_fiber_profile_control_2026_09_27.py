"""Exact abstract minimax controls and symbolic source binding; no optics run."""
import os
for _thread_var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_thread_var]='1'
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import hashlib
import json
import random
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import risley_lattice.affine_fiber_profile_2026_09_27 as fiber
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from risley_lattice.polynomial_contractors import PolynomialContractorNetwork
from risley_lattice.verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def exact(A,y,box,beta=None,eta=None):
    return fiber.interval_affine_problem([(v,v) for v in (beta or [0]*len(y))],
        [[(v,v) for v in row] for row in A],y,box,eta)


def gauss(matrix,rhs):
    """Independent tiny square rational solve, rejecting dependent rows."""
    rows=[list(map(F,row))+[F(b)] for row,b in zip(matrix,rhs)]
    n=len(rows)
    for j in range(n):
        k=next((k for k in range(j,n) if rows[k][j]),None)
        if k is None:return None
        rows[j],rows[k]=rows[k],rows[j]
        pivot=rows[j][j];rows[j]=[v/pivot for v in rows[j]]
        for k in range(n):
            if k==j:continue
            a=rows[k][j];rows[k]=[x-a*y for x,y in zip(rows[k],rows[j])]
    return tuple(row[-1] for row in rows)


def vertices(lp):
    """Independent active-set enumeration, after exact singleton elimination."""
    free=[j for j,(lo,hi) in enumerate(lp['bounds']) if lo<hi]
    singleton={j:lo for j,(lo,hi) in enumerate(lp['bounds']) if lo==hi}
    rows=[];rhs=[]
    for row,b in zip(lp['rows'],lp['rhs']):
        rows.append(tuple(row[j] for j in free))
        rhs.append(b-sum((row[j]*v for j,v in singleton.items()),F(0)))
    for k,j in enumerate(free):
        row=tuple(F(int(i==k)) for i in range(len(free)))
        rows.extend((row,tuple(-v for v in row)));rhs.extend((lp['bounds'][j][1],-lp['bounds'][j][0]))
    if not free:return lp['bounds'][4][0]
    best=None
    for active in combinations(range(len(rows)),len(free)):
        point=gauss([rows[i] for i in active],[rhs[i] for i in active])
        if point is None or any(sum((a*x for a,x in zip(row,point)),F(0))>b for row,b in zip(rows,rhs)):
            continue
        value=point[free.index(4)] if 4 in free else singleton[4]
        best=value if best is None else min(best,value)
    assert best is not None
    return best


def main():
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def rejects(thunk):
        try:thunk()
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return True
        return False
    free4=((-3,3),)*4
    one=((-3,3),(0,0),(0,0),(0,0))
    problems=(
        ('rank zero',exact([[0]*4]*2,[2,-3],free4),F(3)),
        ('rank one common unknown',exact([[1,0,0,0]]*2,[0,2],one),F(1)),
        ('opposite duplicate rows',exact([[1,0,0,0],[-1,0,0,0],[1,0,0,0]],[0,2,0],one),F(1)),
        ('boundary optimum',exact([[1,0,0,0]],[5],one),F(2)),
        ('all singletons',exact([[2,-1,3,0]],[0],((1,1),)*4),F(4)),
        ('rank four',exact([[int(i==j) for j in range(4)] for i in range(4)]+[[1]*4],[0,0,0,0,5],free4),F(1)),
        ('critical gain zero full native geometry',exact([[F(1,100),0,0,0]]*2,[0,2],((50,200),(2,15),(-5,5),(-5,5))),F(1)),
        ('noise boundary retained',exact([[1,0,0,0]]*2,[0,2],one,eta=[1,1]),F(0)),
        ('heterogeneous deterministic noise',exact([[1,0,0,0]]*2,[0,2],one,eta=[0,1]),F(1,2)),
    )
    for name,problem,truth in problems:
        cert=fiber.profile_interval_fiber(problem,max_total_pivots=1000)
        check(name+' exact primal dual profile',cert['lower_bound']==cert['upper_bound']==truth)
        check(name+' fresh row replay',fiber.verify_interval_fiber_profile(problem,cert))
        check(name+' uniform affine witness',fiber._uniform_upper(problem,cert['upper_affine_witness'])==truth)
    problem=problems[1][1];cert=fiber.profile_interval_fiber(problem)
    independent_rows=[exact([[1,0,0,0]],[target],one) for target in (0,2)]
    check('shared hardware exclusion missed by independent sample fibers',cert['lower_bound']==1 and all(
        fiber.profile_interval_fiber(p)['upper_bound']==0 for p in independent_rows))

    # Independent exact vertex enumeration, including degenerate and interval rows.
    rng=random.Random(20260927);enumerated=0
    for case in range(6):
        beta=[(F(-rng.randrange(3),5),F(rng.randrange(3),5)) for _ in range(3)]
        matrix=[]
        for i in range(3):
            row=[]
            for j in range(4):
                mid=F(rng.randrange(-3,4),3) if j<2 else F(0)
                rad=F(rng.randrange(2),7) if j<2 else F(0)
                row.append((mid-rad,mid+rad))
            matrix.append(row)
        p=fiber.interval_affine_problem(beta,matrix,[F(rng.randrange(-4,5),2) for _ in range(3)],
            ((-1,1),(-1,1),(0,0),(0,0)),[F(rng.randrange(2),4) for _ in range(3)])
        for signs,box in fiber._sign_boxes(p['affine_bounds']):
            for variant in ('optimistic','robust'):
                lp=fiber._lp(p,signs,box,variant)
                ans=fiber._simplex(lp,max_pivots=1000,max_rational_bits=4096)
                truth=vertices(lp);enumerated+=1
                check(f'independent active set case{case} sign{signs} {variant}',
                    ans['termination']=='optimal' and ans['lower']==ans['primal'][4]==truth)

    # Cartesian coefficient family with provable nonzero-width profile range.
    p=fiber.interval_affine_problem([(0,0)]*2,[[(1,1),(0,0),(0,0),(0,0)],
        [(F(9,10),F(11,10)),(0,0),(0,0),(0,0)]],[0,2],one)
    c=fiber.profile_interval_fiber(p)
    check('interval profile lower exact',c['lower_bound']==F(20,21))
    check('interval robust upper exact',c['upper_bound']==F(20,19))
    for coefficient in (F(9,10),F(19,20),F(1),F(21,20),F(11,10)):
        fixed=exact([[1,0,0,0],[coefficient,0,0,0]],[0,2],one)
        fixed_c=fiber.profile_interval_fiber(fixed)
        check('whole family contains fixed rational profile '+str(coefficient),
            c['lower_bound']<=fixed_c['lower_bound']==fixed_c['upper_bound']<=c['upper_bound'])
    check('single robust witness works for every coefficient',fiber._uniform_upper(p,c['upper_affine_witness'])==F(20,19))

    for name,limits in (('zero pivots',dict(max_total_pivots=0)),('one global pivot',dict(max_total_pivots=1)),
                        ('bit cap',dict(max_rational_bits=1)),('row cap',dict(max_rows=0)),
                        ('sign cap',dict(max_sign_branches=0))):
        capped=fiber.profile_interval_fiber(problem,**limits)
        check(name+' preserves every branch',len(capped['branches'])==2*capped['sign_branch_count'])
        check(name+' verified honest enclosing range',fiber.verify_interval_fiber_profile(problem,capped)
              and capped['lower_bound']<=1<=capped['upper_bound'] and not capped['physical_existence_proved'])
        if 'max_total_pivots' in limits:check(name+' global ledger',capped['pivots']<=limits['max_total_pivots'])
    check('closed signs retain zero boundary',all(any(all(lo<=x<=hi for x,(lo,hi) in zip(point,box))
        for signs,box in fiber._sign_boxes(problem['affine_bounds'])) for point in ((F(0),)*4,(-3,0,0,0),(3,0,0,0))))
    check('serialized rational replay',fiber.verify_interval_fiber_profile(problem,json.loads(json.dumps(cert,default=str))))
    for name,mutate in (
        ('missing branch',lambda c:c.update(branches=c['branches'][:-1])),
        ('wrong sign',lambda c:c['branches'][0].update(signs=(1,1,1,1))),
        ('negative dual',lambda c:c['branches'][0].update(multipliers=(-1,)*4)),
        ('infeasible primal',lambda c:c['branches'][0].update(primal=(100,0,0,0,0))),
        ('changed lower',lambda c:c.update(lower_bound=F(2))),
        ('changed upper witness',lambda c:c.update(upper_affine_witness=(0,0,0,0))),
        ('physical existence claim',lambda c:c.update(physical_existence_proved=True)),
        ('dropped affine range',lambda c:c.update(affine_bounds=((0,0),)*4)),
        ('forged branch lower',lambda c:c['branches'][0].update(lower=999)),
    ):
        forged=deepcopy(cert);mutate(forged)
        check('proof corruption rejected:'+name,not fiber.verify_interval_fiber_profile(problem,forged))
    for key,value in (('targets',(0,0)),('allowances',(1,1)),('affine_bounds',((0,0),)*4),('row_ids',('wrong','rows'))):
        other=dict(problem);other[key]=value
        check('actual context mismatch rejected:'+key,not fiber.verify_interval_fiber_profile(other,cert))
    for value in (float('nan'),float('inf'),True):
        check('invalid rational rejected:'+str(value),rejects(lambda:exact([[value,0,0,0]],[0],one)))
    decimal=exact([[.1,0,0,0]],[0],one)
    check('float means stored binary rational',decimal['matrix'][0][0][0]==F(.1)!=F(1,10))

    forbidden=AssertionError('Optical evaluation or actual graph contraction forbidden')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'output',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden), \
         patch.object(PolynomialContractorNetwork,'contract',side_effect=forbidden), \
         patch.object(VerifiedLPContractor,'contract',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2);initial=fiber._fingerprint(graph)
        enclosure=fiber.graph_affine_coefficients(graph)
        check('symbolic source whole-graph replay',fiber.verify_graph_affine_coefficients(graph,None,enclosure))
        check('source graph untouched',fiber._fingerprint(graph)==initial)
        check('four full native affine ranges retained',enclosure['affine_bounds']==tuple(map(lambda p:tuple(map(F,p)),((50,200),(2,15),(-5,5),(-5,5)))))
        check('all eighteen physical unknowns retained',enclosure['retained_physical_indices']==tuple(range(18)) and len(enclosure['nonlinear_indices'])==14)
        check('both axis coefficient port mappings',all(row[3 if axis==0 else 2]==(0,0)
            and row[2 if axis==0 else 3]==graph.rational_bounds[graph.variable_names.index(f'output_{axis}_{k}_K')]
            for (axis,k),row in zip(enclosure['row_keys'],enclosure['matrix'])))
        critical=dict(graph.rational_bounds)
        for axis,k in enclosure['row_keys']:
            critical[graph.variable_names.index(f'output_{axis}_{k}_K')]=(F(0),F(0))
        zero=fiber.graph_affine_coefficients(graph,critical)
        check('critical zero source gain accepted without division',all(row[2:]==((0,0),(0,0)) for row in zero['matrix']))
        narrowed=dict(graph.rational_bounds);narrowed[12]=(F(75),F(100))
        local=fiber.graph_affine_coefficients(graph,narrowed)
        check('local full cell binding rejects source enlargement',not fiber.verify_graph_affine_coefficients(graph,None,local))
        extension=deepcopy(graph);extension.inequalities.append(Constraint('extra:source_scope',P.variable(16),'ge'))
        check('additional source obligations accepted as outer projection only',fiber.graph_affine_coefficients(extension)['physical_existence_proved'] is False)
        corruptions=(
            ('output equation',lambda g:g.equalities.__setitem__(next(i for i,c in enumerate(g.equalities) if c.label=='output_0_0_y:value'),Constraint('output_0_0_y:value',P.constant(0),'eq'))),
            ('upstream source equation',lambda g:g.equalities.__delitem__(0)),
            ('closed branch guard',lambda g:g.inequalities.__delitem__(0)),
            ('native prior',lambda g:g.priors.pop()),
            ('sample time contract',lambda g:setattr(g,'dt',F(1,10))),
            ('output map',lambda g:g.output_indices.__setitem__(0,tuple(reversed(g.output_indices[0])))),
            ('physical order',lambda g:g.variable_names.__setitem__(0,'swapped_h')),
        )
        for name,mutate in corruptions:
            bad=deepcopy(graph);mutate(bad)
            check('actual symbolic source corruption rejected:'+name,rejects(lambda:fiber.graph_affine_coefficients(bad)))
        forged=deepcopy(enclosure);forged['matrix']=tuple(((F(0),F(0)),)*4 for _ in enclosure['matrix'])
        check('forged coefficient enclosures rejected',not fiber.verify_graph_affine_coefficients(graph,None,forged))
        check('invalid row selection rejected',rejects(lambda:fiber.graph_affine_coefficients(graph,row_keys=((0,0),(0,0)))))
        for key,value in (('physical_existence_proved',True),('coefficient_rank_assumed',True),
                          ('affine_indices',(12,13)),('retained_physical_indices',tuple(range(14)))):
            forged=deepcopy(enclosure);forged[key]=value
            check('source semantic corruption rejected:'+key,not fiber.verify_graph_affine_coefficients(graph,None,forged))
        sparse=fiber.graph_affine_coefficients(graph,row_keys=((0,0),))
        with patch.object(fiber,'interval_affine_problem',side_effect=AssertionError('No optical record may be instantiated')):
            check('caller default all-row mapping rejects certificate-only row selection before data handling',
                not fiber.verify_graph_fiber_profile(graph,None,None,None,dict(source=sparse,profile={})))
            check('caller sparse mapping rejects a different certificate selection before data handling',
                not fiber.verify_graph_fiber_profile(graph,None,None,None,dict(source=sparse,profile={}),row_keys=((1,0),)))
        full=build_reduced_transfer_graph(200)
        full_enclosure=fiber.graph_affine_coefficients(full)
        check('full200 symbolic source binds all400 coordinate rows',len(full_enclosure['matrix'])==400 and
              len(full_enclosure['row_keys'])==400 and len(full_enclosure['source_cell'])==len(full.variable_names))
        check('full200 keeps same four native unknown ranges',full_enclosure['affine_bounds']==enclosure['affine_bounds']
              and full_enclosure['retained_physical_indices']==tuple(range(18)))

    sources=['risley_lattice/affine_fiber_profile_2026_09_27.py','risley_lattice/poly_dual.py',
        'risley_lattice/reduced_transfer_graph.py','risley_lattice/output_geometry_bridge_2026_09_27.py',
        'experiments/affine_fiber_profile_control_2026_09_27.py','paper/AFFINE_FIBER_PROFILE_2026_09_27.md']
    report=dict(status='PASS',check_count=len(checks),checks=checks,independently_enumerated_rational_LPs=enumerated,
        symbolic_full_source_samples=200,symbolic_full_source_rows=400,
        shared_abstract_profile='1',independent_sample_profiles=['0','0'],interval_profile_range=[str(c['lower_bound']),str(c['upper_bound'])],
        optical_records_instantiated=0,optical_states_evaluated=0,optical_forward_calls=0,actual_optical_graph_contracted=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources if (ROOT/p).exists()})
    destination=ROOT/'experiments/results/universal_attack_2026_09_27/affine_fiber_profile_control.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'checks;',enumerated,'independent exact active-set LP comparisons')


if __name__=='__main__':main()
