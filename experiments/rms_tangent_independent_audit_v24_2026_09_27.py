"""Independent exact generic tests and source-only tangent review."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch
import sympy as sp
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import rms_tangent_v24_2026_09_27 as gate
from risley_lattice.algebraic_graph import Polynomial,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


def family(hidden=False):
    b=gate.ar.ExpressionBuilder();q=b.input('t');one=b.constant(1);z=b.constant(0)
    rows=((one,z,z,z),(q,one,z,z),(z,q,one,z),(z,z,q,z))
    rhs=(-q*q*q,q.square(),-q,one);factor=q.square()-F(1,4) if hidden else one
    outputs={};names=[]
    for i,(row,r) in enumerate(zip(rows,rhs)):
        beta='offset'+str(i);cols=tuple('entry'+str(i)+':'+str(j) for j in range(4))
        outputs[beta]=-factor*r;outputs.update(zip(cols,row));names.append((beta,cols))
    return b.freeze(outputs),tuple(names)


def constants(A,beta):
    builder=gate.ar.ExpressionBuilder();out={};rows=[]
    for i,(row,v) in enumerate(zip(A,beta)):
        bn='offset'+str(i);cn=tuple('a'+str(i)+':'+str(j) for j in range(4))
        out[bn]=builder.constant(F(v));out.update((n,builder.constant(F(a))) for n,a in zip(cn,row));rows.append((bn,cn))
    return builder.freeze(out),tuple(rows)


def main():
    checks=[]
    def check(name,value):assert bool(value),name;assert name not in checks;checks.append(name)
    q=sp.symbols('q');C=sp.Matrix([[1,0,0,0],[q,1,0,0],[0,q,1,0],[0,0,q,0]]);b=sp.Matrix([-q**3,q*q,-q,1])
    check('independent rankthree normal is orthogonal to every column',all(sp.expand(v)==0 for v in C.T*b))
    check('normal energy has positive constant term',sp.expand((b.T*b)[0])==1+q*q+q**4+q**6)
    left=C.subs(q,1)*sp.Matrix([0,1,1,0])-b.subs(q,1)
    right=C.subs(q,-1)*sp.Matrix([0,1,-1,0])-b.subs(q,-1)
    check('distinct cube residuals certify convex hull zero',left==sp.Matrix([1,0,3,0]) and right==-left)
    src,rows=family();keys=((10,0),(1,0),(7,0),(3,0));targets={k:0 for k in keys};cube=((-1,1),)*4
    opts=dict(sample_count=11,axis_rms=(F(1,8),0),axis_weights=(1,0));inputs={'t':(F(-1),F(1))}
    proof=gate.enclose_tangent_program(src,inputs,targets,rows,keys,cube,**opts)
    check('different nonconvex family excludes over entire nonlinear interval',proof['status']=='ready' and proof['excluded'])
    check('correlated rankthree lower surplus is exact53over64',proof['surplus_interval']==(F(53,64),F(245,64)))
    check('all collected gradients vanish before support',all(proof['evaluation']['output_intervals'][n]==(0,0) for n in gate.COLLECTED_GRADIENT))
    check('uncollected support loses the cancellation',not gate.enclose_tangent_program(src,inputs,targets,rows,keys,cube,max_terms=0,**opts)['excluded'])
    check('whole-cell caller replay passes',gate.verify_tangent_enclosure(src,inputs,targets,proof,rows,keys,cube,**opts))
    hidden,hrows=family(True)
    def hp(t):return gate.enclose_tangent_program(hidden,{'t':t},targets,hrows,keys,cube,**dict(opts,axis_rms=(0,0)))
    check('exterior successes coexist with exact interior fits',hp(F(-1))['excluded'] and hp(F(1))['excluded'] and F(1,2)**2-F(1,4)==0)
    check('entire interval containing both interior fits survives',not hp(inputs['t'])['excluded'])

    # Dense prescribed KKT examples use original residual sums and a separate linear solve.
    C=sp.Matrix([[1,1,0,0],[0,1,1,0],[0,0,1,1],[1,0,0,2],[1,-2,1,0],[0,1,-1,2]])
    keys=((18,1),(2,0),(11,1),(4,0),(16,0),(0,1));weights=(F(2,7),F(5,7));W=sp.diag(*(weights[a] for _,a in keys))
    bounds=((-4,2),(1,5),(-2,8),(3,7));mid=sp.Matrix([F(a+b,2) for a,b in bounds]);rad=[F(b-a,2) for a,b in bounds]
    A=C*sp.diag(*(1/v for v in rad));beta=sp.Matrix([1,-1,2,-2,3,-3]);src,rows=constants(A.tolist(),beta)
    eta=(F(1,10),F(1,12));budget=19*sum(weights[a]*eta[a]**2 for a in range(2));minima=0
    for signs in product((-1,0,1),repeat=3):
        x0=sp.Matrix(list(signs)+[sp.Rational(1,5)])
        grad=sp.Matrix([-sp.Rational(j+1,3)*v for j,v in enumerate(signs)]+[0])
        tail=sp.Matrix([sp.Rational(2,3),-sp.Rational(3,4)])
        first=(C[:4,:].T*W[:4,:4]).inv()*(grad/2-C[4:,:].T*W[4:,4:]*tail)
        residual=first.col_join(tail);rhs=C*x0-residual;y=rhs+beta+A*mid
        p=gate.enclose_tangent_program(src,{},dict(zip(keys,map(F,y))),rows,keys,bounds,sample_count=19,
            axis_rms=eta,axis_weights=weights,anchor=tuple(map(F,x0)),bits=192)
        minimum=F((residual.T*W*residual)[0]);lo,hi=p['surplus_interval']
        assert p['status']=='ready' and lo<=minimum-budget<=hi and hi-lo<F(1,2**140)
        assert C.T*W*residual==grad/2
        minima+=1
    check('27 independent dense prescribed KKT minima match',minima==27)
    check('sparse original N is not selected row count',p['original_sample_count']==19 and len(keys)==6)
    anchor=sp.Matrix([sp.Rational(1,2),-sp.Rational(1,3),0,sp.Rational(3,4)])
    g=2*C.T*W*(C*anchor-rhs)
    lower=F(((C*anchor-rhs).T*W*(C*anchor-rhs))[0]-(g.T*anchor)[0]-sum(abs(v) for v in g))
    p=gate.enclose_tangent_program(src,{},dict(zip(keys,map(F,y))),rows,keys,bounds,sample_count=19,
        axis_rms=eta,axis_weights=weights,anchor=tuple(map(F,anchor)),bits=192)
    probes=0
    for values in product((-1,0,1),repeat=4):
        r=C*sp.Matrix(values)-rhs;assert F((r.T*W*r)[0])>=lower;probes+=1
    check('nonoptimal anchor independently bounded by81 cube probes',probes==81 and p['surplus_interval'][0]<=lower-budget<=p['surplus_interval'][1])
    altered=deepcopy(p);altered['whole_nonlinear_cell_enclosed']=1
    check('typed whole-cell metadata cannot be forged',not gate.verify_tangent_enclosure(src,{},dict(zip(keys,map(F,y))),altered,rows,keys,bounds,
        sample_count=19,axis_rms=eta,axis_weights=weights,anchor=tuple(map(F,anchor))))
    check('caller settings mismatch cannot reuse program',gate.enclose_tangent_program(src,{},dict(zip(keys,map(F,y))),rows,keys,bounds,
        sample_count=19,axis_rms=eta,axis_weights=weights,anchor=tuple(map(F,anchor)),compiled=p['compiled'],max_terms=1)['status']=='unresolved')

    forbidden=AssertionError('Optical numerical evaluation forbidden in independent audit')
    with patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'observation_constraints',side_effect=forbidden), \
         patch.object(Polynomial,'evaluate',side_effect=forbidden), \
         patch.object(gate.ar,'evaluate_dag',side_effect=forbidden), \
         patch.object(gate.ar,'verify_evaluation',side_effect=forbidden), \
         patch.object(gate.old.extension,'evaluate_dag',side_effect=forbidden), \
         patch.object(gate.old.extension,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(gate,'enclose_tangent_program',side_effect=forbidden), \
         patch.object(gate,'certify_optical_tangent',side_effect=forbidden), \
         patch.object(gate,'verify_optical_tangent_certificate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(6);before=gate.old._fingerprint(graph)
        selected=((5,1),(1,0),(3,1),(4,0));ax=(F(1,3),F(-2,5),F(1,4),F(0))
        opts=dict(row_keys=selected,axis_weights=(F(3,7),F(4,7)),anchor=ax)
        compiled=gate.compile_optical_tangent(graph,max_polynomial_operations=3000,**opts)
        check('independent six-sample sparse source compiles',compiled['status']=='ready')
        check('actual source replays from caller rows and anchor',gate.verify_optical_tangent(graph,compiled,**opts))
        d=compiled['declaration'];pr=compiled['program']
        check('actual clock row order and all18 coordinates retained',d['row_keys']==selected and d['sample_count']==6 and len(d['input_names'])==14
              and d['affine_bounds']==gate.old.extension.NATIVE_AFFINE_BOX and d['rational_sample_step']==graph.dt)
        check('only formal targets and noise inputs added',len(pr['dag'].input_names)==20 and len(d['formal_target_names'])==4)
        check('source prefix retained under bounded collection fallback',pr['dag'].nodes[:len(compiled['source']['dag'].nodes)]==compiled['source']['dag'].nodes)
        narrow=deepcopy(graph);narrow.rational_bounds[10]=(F(3,2),F(8,5));narrow.rational_bounds[17]=(F(-1),F(1))
        narrow.inequalities.append(Constraint('audit24:source',Polynomial.variable(16),'ge'))
        n=gate.compile_optical_tangent(narrow,max_polynomial_operations=3000,**opts)
        check('narrower original restrictions remain bound',n['status']=='ready' and n['declaration']['input_bounds'][10]==(F(3,2),F(8,5))
              and not gate.verify_optical_tangent(graph,n,**opts))
        cap=gate.compile_optical_tangent(graph,data_radius=35,max_polynomial_operations=3000,**opts)
        check('data cap is a distinct unverified source premise',cap['status']=='ready' and not cap['declaration']['data_cap_verified']
              and not gate.verify_optical_tangent(graph,cap,**opts))
        forged=deepcopy(compiled);forged['program']['context']['sample_count']=4
        check('fresh source reconstruction refuses reduced RMS N',not gate.verify_optical_tangent(graph,forged,**opts))
        check('original graph remains unchanged',gate.old._fingerprint(graph)==before)

    paths=('risley_lattice/rms_tangent_v24_2026_09_27.py','paper/RMS_TANGENT_V24_2026_09_27.md','experiments/rms_tangent_v24_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/rms_tangent_v24.json',
        'paper/RMS_TANGENT_INDEPENDENT_AUDIT_V24_2026_09_27.md','experiments/rms_tangent_independent_audit_v24_2026_09_27.py',
        'risley_lattice/affine_rms_source_v23_2026_09_27.py','risley_lattice/cofactor_expression_2026_09_27.py','risley_lattice/center_extension_compiler_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,defects_found=0,
        independent_dense_KKT_minima=minima,independent_cube_probes=probes,
        independent_rankthree_moving_family=True,exact_fixed_dual_obstruction=True,
        original_separate_axis_RMS_preserved=True,actual_source_symbolic_replay_verified=True,
        numerical_optical_wrappers_executed=False,actual_optical_exclusion_proved=False,full18_recovery_proved=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/universal_attack_2026_09_27/rms_tangent_independent_audit_v24.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),sha256=sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
