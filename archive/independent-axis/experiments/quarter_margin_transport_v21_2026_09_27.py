"""Free scalar proof, unrelated generic costs, symbolic original source only."""
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import json
import sys
import sympy as sp

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice import quarter_margin_transport_v21_2026_09_27 as k
from risley_lattice import row_coupling_v20_2026_09_27 as old
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import center_extension_compiler_2026_09_27 as extension
from risley_lattice import flat_terminal_reference_source_v18_2026_09_27 as flat
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph,ReducedTransferGraph
from risley_lattice.algebraic_graph import Polynomial


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        assert name not in checks
        checks.append(name)
    # No native optical parameter is ever substituted into these free symbols.
    q,T,R,c,s=sp.symbols('q T R c s',nonzero=True)
    a,B=q*c-T*s,q*s+T*c;b,v=q*c-R*s,q*s+R*c
    Delta=T-R;w=(R+v)/(1+c);M=B*R/(v*T)
    basis=sp.groebner([c*c+s*s-1,q*q+R*R-1],c,q,s,R,T)
    def ident(name,value):
        num=sp.cancel(value).as_numer_denom()[0]
        check(name,basis.reduce(sp.expand(num))[1]==0)
    ident('convex transfer first difference',q-b-s*w)
    ident('convex transfer second difference',b-a-s*Delta)
    ident('convex transfer weighted relation',b*(w+Delta)-w*a-Delta*q)
    ident('outgoing vertical from unit identity',b*b+v*v-1)
    ident('inverse transfer factorization',1/M-(c-a*s/B)*(c+q*s/R))
    ident('face derivative vertical cancellation',v*Delta/(c*R)/v**3-Delta/(c*R*v*v))
    oldD=s*Delta*(c/T+q*q*v*(T+R)/T**3)
    newD=s*(c*(1-(T*T+q*q)*(R/T)**3)+s*(T*T-R*R)*(q/T)**3)
    ident('cancellation preserving incoming contact',oldD-newD)
    nn,x=sp.symbols('nn x')
    check('glass versus air normal squared nonnegative identity',sp.expand(nn**2-x*x-nn**2*(1-x*x)-(nn**2-1)*x*x)==0)
    scalar=(
        ('binary64 prior enclosed',F(1.3)>F(13,10) and F(1.8)<F(29,16)),
        ('preliminary vertical floor without convexity',F(1,2)*F(24,25)-F(7,8)*F(13,50)==F(101,400)>F(1,4)),
        ('native beam starts inside convex barrier',F(7,16)**2<F(3,4)),
        ('quarter B and T floors',F(13,10)**2-F(3,4)==F(47,50)>F(24,25)**2),
        ('correlated horizontal to glass ratio',F(75,94)<F(9,10)**2),
        ('root difference cap',F(9,8)**2+F(9,8)>F(29,16)**2-1),
        ('q incoming derivative cap',F(475,384)<F(5,4)),
        ('q face derivative cap',F(29,16)/F(24,25)==F(725,384)<F(19,10)),
        ('correlated inverse gain cap',F(475,384)*F(291,200)==F(1843,1024)<F(9,5)),
        ('face derivative cap',F(9,8)*(1+F(7,8)*F(13,50)/(F(24,25)*F(1,2)))==F(849,512)<F(5,3)),
        ('face tangent derivative cap',F(9,8)/(F(24,25)*F(1,2)*F(1,2)**2)==F(75,8)),
        ('correlated glass derivative cap',F(25,8)*(1+F(9,10)**2)==F(181,32)<6),
        ('correlated C contact cap',F(617,500)*F(2831,4000)==F(1746727,2000000)<F(7,8)),
        ('correlated D contact cap',F(13,50)*(1+F(13,50)*F(27,40))==F(30563,100000)<F(31,100)),
        ('strict half anchor bound',F(1,2)<F(17,24)**2),
        ('new first loss barrier reserve',F(3,4)-(F(17,24)+k.TUBE_RADIUS)**2==F(23,9216)>0))
    for name,value in scalar:check(name,value)
    rows=((F(19,10),0,0),(F(5,4)*F(5,3),F(19,10),0),
          (F(5,4)*F(9,5)*F(5,3),F(5,4)*F(5,3),F(19,10)))
    check('triangular sensitivity chain matches weights',rows[-1]==k.TUBE_WEIGHTS)
    check('last sensitivity row dominates every earlier row',all(x<=y for row in rows for x,y in zip(row,k.TUBE_WEIGHTS)))
    check('new sufficient tube contains old tube',all(x/k.TUBE_RADIUS<y/old.TUBE_RADIUS for x,y in zip(k.TUBE_WEIGHTS,old.TUBE_WEIGHTS)))
    U=F(11,8);Q1=5+6*F(15,32)+3*F(7,16)/F(6,5)
    check('first position retains native source and beam',Q1==F(285,32))
    qb=[Q1/50]
    for _ in range(2):qb.append(U*qb[-1]+F(21,40)+F(27,500))
    check('all native position envelopes reconstructed',qb==[F(57,320),F(52731,64000),F(876489,512000)])
    e=[None,None,None,F(0)]
    for i in (3,2,1):
        ell=F(1) if i==3 else F(3,10)
        e[i-1]=U**(3-i)*(F(33,200)+F(72,5)*(ell+F(31,100)*qb[i-1]))+F(9,5)*e[i]
    check('full backward angular adjoints',e==[F(81709196541,800000000),F(4095720537,80000000),F(710620431,32000000),F(0)])
    caps=tuple(F(75,8)*U**(3-i)*((F(1) if i==3 else F(3,10))+F(7,8)*qb[i-1])+F(849,512)*e[i] for i in (1,2,3))
    check('all original output derivative constants',caps==(F(3808220642163,40960000000),F(818937508419,16384000000),F(30694269,1310720)))
    check('rounded caps rigorous and substantially tighter',all(a<b and factor*b<c for a,b,c,factor in zip(caps,k.UPPER,old.UPPER,(21,17,8))))
    # Generic declared inequalities, not an optical point or observation.
    spec=dict(delta_intervals=((F(1,25),)*2,(0,0),(0,0)),distance=(1,2),native_fifteen=True,anchor_half=True)
    cost=k.coupling_cost(**spec)
    check('new tube admits a formerly unresolved generic comparison',cost['upper']==F(186,25) and old.coupling_cost(**spec)['upper'] is None)
    edge={**spec,'delta_intervals':((F(1,24),)*2,(0,0),(0,0))}
    check('closed sufficient tube boundary admitted',k.coupling_cost(**edge)['tube_size']==k.TUBE_RADIUS and k.coupling_cost(**edge)['upper'] is not None)
    outside={**edge,'delta_intervals':((F(1,24)+F(1,1000000),)*2,(0,0),(0,0))}
    check('outside tube without another premise retained',k.coupling_cost(**outside)['upper'] is None)
    duplicate=dict(delta_intervals=((0,0),)*3,distance=(1,2))
    check('identical state remains exact without margin premise',k.coupling_cost(**duplicate)['upper']==0)
    near={**spec,'delta_intervals':((F(1,1000),)*2,(0,0),(0,0))}
    keys=((0,0),(1,0));values=(1,0);specs={(0,1):near};flows=((0,1,1),)
    context=dict(sample_count=4,axis_rms=(F(1,4),0))
    proof=k.flow_certificate(keys,values,specs,flows,**context)
    check('generic strict separation from improved cap',proof['excluded'] and not old.flow_certificate(keys,values,specs,flows,**context)['excluded'])
    check('original N retained for a sparse row subset',proof['separate_axis_noise_squared']==(F(1,2),0) and proof['gap']==F(407,500))
    check('fresh typed flow replay',k.verify_flow_certificate(keys,values,specs,flows,proof,**context))
    bad=deepcopy(proof);bad['excluded']=1
    check('Boolean integer alias rejected',not k.verify_flow_certificate(keys,values,specs,flows,bad,**context))
    check('generic proof cannot assert actual optical provenance',proof['actual_optical_exclusion_proved'] is False and proof['source_binding_verified'] is False)

    def forbidden(*args,**kwargs):raise AssertionError('Numerical optical entry point forbidden')
    blocked=((arithmetic,'evaluate_dag'),(arithmetic,'verify_evaluation'),(extension,'evaluate_dag'),
        (extension,'enclose_extension_coefficients'),(ReducedTransferGraph,'evaluate'),
        (ReducedTransferGraph,'witness_from_theta'),(ReducedTransferGraph,'observation_constraints'),
        (Polynomial,'evaluate'),(k,'certify_quarter_source'),(k,'verify_quarter_certificate'),(old,'certify_row_coupling_source'))
    with ExitStack() as stack:
        for owner,name in blocked:stack.enter_context(patch.object(owner,name,forbidden))
        graph=build_reduced_transfer_graph(4);before=flat._fingerprint(graph)
        pairs=(((3,0),(0,0)),((0,1),(2,1)))
        compiled=k.compile_quarter_source(graph,pairs)
        check('actual original source compiles without numerical evaluation',compiled['status']=='ready')
        dec=compiled['declaration'];parent=compiled['parent_program']
        check('source graph unmodified and full original carrier preserved',flat._fingerprint(graph)==before and compiled['dag']==parent['dag'])
        check('all18 coordinates and original clock retained',len(compiled['dag'].input_names)==18 and dec['sample_count']==4 and dec['sample_step']==F(1,20))
        check('new theorem constants bound to actual source declaration',dec['tube_weights']==k.TUBE_WEIGHTS and dec['tube_radius']==k.TUBE_RADIUS and dec['upper']==k.UPPER)
        check('original selected row bindings retained',dec['pairs']==pairs and dec['row_keys']==((3,0),(0,0),(0,1),(2,1)))
        check('all actual source indices retained',all(row['actual_output_index']==graph.output_indices[row['sample']][row['axis']] for row in dec['original_row_bindings']))
        check('fresh symbolic source replay',k.verify_quarter_source(graph,pairs,compiled))
        bad=deepcopy(compiled);bad['declaration']['upper']=(1,2,3)
        check('forged theorem rejected by fresh source replay',not k.verify_quarter_source(graph,pairs,bad))
        check('resource refusal yields no partial source proof',k.compile_quarter_source(graph,pairs,max_nodes=1)['status']=='unresolved')
        check('source compilation does not qualify an observed row',dec['data_qualification_verified'] is False and compiled['actual_optical_exclusion_proved'] is False)
    paths=('risley_lattice/quarter_margin_transport_v21_2026_09_27.py','paper/QUARTER_MARGIN_TRANSPORT_V21_2026_09_27.md',
        'experiments/quarter_margin_transport_v21_2026_09_27.py','risley_lattice/row_coupling_v20_2026_09_27.py',
        'paper/ROW_COUPLING_V20_2026_09_27.md','paper/FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        tube_weights=list(map(str,k.TUBE_WEIGHTS)),tube_radius=str(k.TUBE_RADIUS),absolute_response_upper=list(map(str,k.UPPER)),
        exact_response_upper=list(map(str,caps)),symbolic_source_nodes=compiled['node_count'],symbolic_source_samples=4,
        numerical_source_wrapper_executed=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,optical_forward_calls=0,
        optical_observations_instantiated=0,physical_rotor_numerical_evaluations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/quarter_margin_transport_v21.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','check_count','symbolic_source_nodes','absolute_response_upper')}))


if __name__=='__main__':main()
