"""Exact compiled-rotor identities and numerical phase parity; no truth input."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from fractions import Fraction as F
import json
from pathlib import Path
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from risley_lattice import exterior_relaxation as relax
from risley_lattice import exact_smt_graph as optical
from risley_lattice import exact_real_backend as backend
HERE=Path(__file__).resolve().parent


def cmul(a,b):
    return a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]


def cpow(a,k):
    result=(F(1),F(0))
    while k:
        if k&1:result=cmul(result,a)
        k>>=1
        if k:a=cmul(a,a)
    return result


def parse(text):
    tokens=iter(re.findall(r'\(|\)|[^\s()]+',text))
    def one(token):
        if token != '(':
            return token
        result=[]
        while True:
            nxt=next(tokens)
            if nxt==')':return result
            result.append(one(nxt))
    result=one(next(tokens))
    assert list(tokens)==[]
    return result


def evaluate(tree,values):
    if isinstance(tree,str):
        if tree in values:return values[tree]
        return F(tree)
    op,*children=tree
    args=[evaluate(c,values) for c in children]
    if op=='+':return sum(args,F(0))
    if op=='-':return -args[0] if len(args)==1 else args[0]-args[1]
    if op=='*':
        value=F(1)
        for a in args:value*=a
        return value
    if op=='/':return args[0]/args[1]
    if op=='=':return args[0]==args[1]
    if op=='>=':return args[0]>=args[1]
    if op=='<=':return args[0]<=args[1]
    raise ValueError(op)


indices=[0,1,2,50,100,199]
graph=optical.export_graph(indices,prefix='relaxed_',observations={k:(0,0) for k in indices},eta=0)
declarations,assertions=relax._shared_rotors(graph['metadata'],relax.rational_prior_bounds())
values={}
prefix='relaxed_normalized_'
for i in range(1,4):
    h,p,a=F(i-2,7),F(2-i,11),F(i,20)
    values.update({f'relaxed_h{i}':h,f'relaxed_p{i}':p,f'relaxed_a{i}':a})
    for kind,q in (('step',h),('phase',p)):
        values[f'{prefix}{kind}_{i}_c']=(1-q*q)/(1+q*q)
        values[f'{prefix}{kind}_{i}_s']=2*q/(1+q*q)
    for k in indices:
        numerator=cmul(cpow((F(1),p),2),cpow((F(1),h),2*k))
        denominator=(1+p*p)*(1+h*h)**k
        values[f'relaxed_u_{i}_{k}']=a*numerator[0]/denominator
        values[f'relaxed_w_{i}_{k}']=a*numerator[1]/denominator
for line in assertions:
    command=parse(line)
    assert command[0]=='assert'
    relation=command[1]
    if relation[0]=='=' and isinstance(relation[1],str) and relation[1] not in values:
        values[relation[1]]=evaluate(relation[2],values)
    assert evaluate(relation,values),line

# Independently compare the normalized recurrence with direct trigonometric
# physical rotations at the observation-only candidate. This is a diagnostic,
# while the check above evaluates generated constraints in exact rationals.
candidate=json.loads((HERE.parent/'discovery/candidate.json').read_text())['result']['parameters']
errors=[]
for i in range(3):
    h,p,a=np.tan(np.pi*candidate[i]/20),np.tan(np.pi*candidate[i+6]/360),np.tan(np.pi*candidate[i+3]/180)
    step=complex((1-h*h)/(1+h*h),2*h/(1+h*h))
    phase=complex((1-p*p)/(1+p*p),2*p/(1+p*p))
    for k in range(200):
        rotor=a*phase*step**k
        angle=np.pi*candidate[i+6]/180+2*np.pi*candidate[i]*k/20
        errors.append(abs(rotor-a*np.exp(1j*angle)))
assert max(errors)<1e-12

record=json.loads((HERE.parent/'discovery/record.json').read_text())
y=[[F(v) for v in row] for row in record['positions']]
query=relax.build_relaxed_exterior_query(y,eta=F(record['eta']),candidate=[F(v) for v in candidate],
    tolerance=F(record['tolerance']),exterior_sample_indices=indices,side=(0,'lower'),
    shared_rotors=True,lift_definitions=True)
backend._commands(query['smt2'],'QF_NRA')
assert len(query['graph_audit']['original_rotor_constraints_replaced'])==9*len(indices)
result=dict(exact_generated_assertions_checked=len(assertions),rational_prisms=3,sample_indices=indices,
    direct_phase_parity_max_abs_error=max(errors),parity_samples=200,
    full_query_parse_passed=True,graph_audit=query['graph_audit'],source_hashes=query['source_hashes'],
    truth_file_read=False,global_exclusions_proved=0)
(HERE/'rotor_controls.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('graph_audit','source_hashes')}))
