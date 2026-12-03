"""Structural compiler audit with every numerical optical entry point blocked."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import center_extension_compiler_2026_09_27 as compiler
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import reduced_transfer_graph as reduced
from risley_lattice.algebraic_graph import Polynomial as P,Constraint
from risley_lattice.reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph


class Structure:
    """Inspect node identities and dependencies; never compute any node value."""
    def __init__(self,dag):
        self.nodes=dag.nodes;self.outputs=dict(dag.outputs)
        self.lookup={n:i for i,n in enumerate(dag.nodes)}
    def node(self,op,*args,value=None):
        return self.lookup[arithmetic.Node(op,tuple(args),value)]
    def constant(self,value):return self.node('constant',value=F(value))
    def plus(self,a,b):return self.node('add',a,b)
    def minus(self,a,b):return self.plus(a,self.node('neg',b))
    def times(self,a,b):return self.node('square',a) if a==b else self.node('mul',a,b)
    def over(self,a,b):return self.times(a,self.node('reciprocal',b))
    def clip(self,a,lo,hi):
        return self.node('minimum',self.node('maximum',a,self.constant(lo)),self.constant(hi))
    def unclipped(self,index,lo,hi):
        top=self.nodes[index];assert top.op=='minimum' and top.args[1]==self.constant(hi)
        low=self.nodes[top.args[0]];assert low.op=='maximum' and low.args[1]==self.constant(lo)
        return low.args[0]
    def factors(self,index):
        node=self.nodes[index];assert node.op=='mul';return node.args
    def difference(self,index):
        node=self.nodes[index];assert node.op=='add'
        negative=self.nodes[node.args[1]];assert negative.op=='neg'
        return node.args[0],negative.args[0]


def main():
    checks=[]
    def check(label,value):
        assert value,label;checks.append(label)
    forbidden=AssertionError('Numerical optical expression evaluation forbidden')
    with patch.object(compiler,'enclose_extension_coefficients',side_effect=forbidden), \
         patch.object(compiler,'evaluate_dag',side_effect=forbidden), \
         patch.object(compiler,'verify_evaluation',side_effect=forbidden), \
         patch.object(arithmetic,'evaluate_dag',side_effect=forbidden), \
         patch.object(arithmetic,'verify_evaluation',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'evaluate',side_effect=forbidden), \
         patch.object(ReducedTransferGraph,'witness_from_theta',side_effect=forbidden), \
         patch.object(P,'evaluate',side_effect=forbidden):
        graph=build_reduced_transfer_graph(2)
        original=compiler._fingerprint(graph)
        compiled=compiler.compile_center_extension(graph)
        check('canonical two-sample source compiles without any evaluation',compiled['status']=='ready')
        check('fresh actual-source replay accepts the compiled expression',compiler.verify_center_extension(graph,compiled))
        decl=compiled['declaration'];s=Structure(compiled['dag'])
        check('four native affine ranges remain free on the original source',
              decl['affine_bounds']==((50,200),(2,15),(-5,5),(-5,5)))
        check('all fourteen transformed nonlinear inputs preserve source order',
              decl['nonlinear_indices']==tuple(range(12))+(14,15)
              and decl['input_names']==compiled['dag'].input_names==compiler.INPUT_NAMES)
        check('default row association is sample-major and retains both axes',
              decl['row_keys']==((0,0),(0,1),(1,0),(1,1))
              and all(b['actual_output_index']==graph.output_indices[b['sample']][b['axis']]
                      for b in decl['row_bindings']))
        check('scope does not assert native membership or physical existence',
              compiled['physical_existence_proved'] is False and decl['data_cap_verified'] is False
              and decl['prior_degrees_converted_to_native_membership'] is False)
        check('full native affine box and fixed theorem prior are explicit',
              decl['full_native_affine_box_retained'] is True
              and decl['source_extra_constraints_not_certified_by_profile_upper'] is True
              and compiler.NATIVE_AFFINE_BOX==((50,200),(2,15),(-5,5),(-5,5))
              and len(compiler.THEOREM_PRIOR_BOUNDS)==18)
        g=F(11,8);G=(F(33,64),F(99,80),F(33,20))
        Tcaps=(F(17,10),F(166,15),F(10000,27));tau=(F(51,100),F(9,100),F(27,10000))
        for binding in decl['row_bindings']:
            k,axis=binding['sample'],binding['axis']
            gains=[];offsets=[];slopes=[];previous_u=None
            for i in range(3):
                prefix=f'guard_{k}_{axis}_{i}'
                raw_t=s.outputs[prefix+'_raw_t'];D=s.outputs[prefix+'_raw_D'];E=s.outputs[prefix+'_E']
                # Extract raw E independently; equality to the diagnostic raw t
                # prevents a denominator-clamped t from entering the numerator.
                qt,vu=s.difference(E);Q,t_reference=s.factors(qt);V,raw_u=s.factors(vu)
                check(f'{prefix}: normal numerator uses exact raw direction',t_reference==raw_t)
                qb,vx=s.difference(D);same_Q,B=s.factors(qb);same_V,x=s.factors(vx)
                check(f'{prefix}: glass/normal source signs are consistent',same_Q==Q and same_V==V)
                if previous_u is not None:
                    check(f'{prefix}: raw unit horizontal component propagates',x==previous_u)
                previous_u=raw_u
                raw_t_expression=s.unclipped(raw_t,-1,1)
                raw_u_expression=s.unclipped(raw_u,-1,1)
                st,cchi=s.nodes[raw_t_expression].args
                face_s,tangent=s.factors(st);face_c,chi=s.factors(cchi)
                check(f'{prefix}: raw rotation uses the root diagnostic',
                      s.nodes[raw_t_expression].op=='add' and chi==s.outputs[prefix+'_chi']
                      and raw_u_expression==s.minus(s.times(face_c,tangent),s.times(face_s,chi)))
                check(f'{prefix}: tangent comes from incoming direction and glass root',
                      s.outputs[prefix+'_raw_tangent']==s.plus(s.times(face_c,x),s.times(face_s,B)))
                td=s.clip(raw_t,tau[i],1);Dd=s.clip(D,F(83,100),F(19,10))
                A=s.clip(s.over(s.times(B,E),s.times(td,Dd)),0,g)
                Bg=s.clip(s.over(s.times(A,x),B),-G[i],G[i])
                T=s.clip(s.over(raw_u,td),-Tcaps[i],Tcaps[i])
                check(f'{prefix}: capped transfers use raw E and incoming x',
                      all(type(j) is int for j in (td,Dd,A,Bg,T)))
                gains.append(A);offsets.append(Bg);slopes.append(T)
            A1,A2,A3=gains;B1,B2,B3=offsets;T1,T2,T3=slopes
            K2=s.clip(s.times(A2,A1),0,g*g);K=s.clip(s.times(A3,K2),0,g**3)
            hc=g*G[0]+G[1];H2=s.clip(s.plus(s.times(A2,B1),B2),-hc,hc)
            hc=g*hc+G[2];H=s.clip(s.plus(s.times(A3,H2),B3),-hc,hc)
            jc=g*Tcaps[0]+Tcaps[1];J2=s.clip(s.plus(s.times(A2,T1),T2),-jc,jc)
            jc=g*jc;J=s.clip(s.times(A3,J2),-jc,jc)
            beam=s.node('input',value=('b_x','b_y')[axis])
            beta=s.plus(s.times(s.times(s.constant(6),beam),K),s.times(s.constant(3),H))
            check(f'row {k},{axis}: exact affine coefficient composition and axis column',
                  s.outputs[binding['beta']]==beta and tuple(s.outputs[n] for n in binding['matrix'])
                  ==(T3,J,K if axis==0 else s.constant(0),K if axis==1 else s.constant(0)))
        # A free amplitude descriptor, not an observation or optical state.
        mode=compiler.compile_center_extension(graph,data_radius=F(50))
        check('optional mode binds exact refined normalized-root floors',
              mode['status']=='ready' and mode['declaration']['required_normalized_root_margins'][1]
              ==F(561437452800,216262877340829)
              and mode['declaration']['required_normalized_root_margins'][2]>F(1,25))
        check('caller must select the same data-radius mode for replay',
              compiler.verify_center_extension(graph,mode,data_radius=F(50))
              and not compiler.verify_center_extension(graph,mode)
              and not compiler.verify_center_extension(graph,mode,data_radius=F(49)))
        keys=((1,1),(0,0));sparse=compiler.compile_center_extension(graph,row_keys=keys)
        check('caller-owned sparse row mapping is required by replay',
              compiler.verify_center_extension(graph,sparse,row_keys=keys)
              and not compiler.verify_center_extension(graph,sparse)
              and not compiler.verify_center_extension(graph,sparse,row_keys=tuple(reversed(keys))))
        for value in (True,-1,F(165063,3125),F(53),50.0):
            check('invalid exact data-radius contract is unresolved '+str(value),
                  compiler.compile_center_extension(graph,data_radius=value)['status']=='unresolved')
        check('node cap returns no usable partial DAG',
              compiler.compile_center_extension(graph,max_nodes=0)['status']=='unresolved'
              and compiler.compile_center_extension(graph,max_nodes=0)['dag'] is None)
        local=deepcopy(graph)
        local.rational_bounds[12]=(F(100),F(150))
        local.rational_bounds[0]=(F(-1,3),F(1,3))
        local.inequalities.append(Constraint('audit:extra_source_obligation',P.variable(0)+1,'ge'))
        local_compiled=compiler.compile_center_extension(local)
        check('a restricted source still profiles the full native affine box',
              local_compiled['status']=='ready'
              and local_compiled['declaration']['affine_bounds']==compiler.NATIVE_AFFINE_BOX
              and local_compiled['declaration']['source_affine_bounds'][0]==(100,150)
              and local_compiled['declaration']['input_bounds'][0]==(F(-1,3),F(1,3)))
        check('local source provenance and extra obligations are bound separately',
              compiler.verify_center_extension(local,local_compiled)
              and not compiler.verify_center_extension(graph,local_compiled)
              and not compiler.verify_center_extension(local,compiled))
        changed_lower=reduced.LO.copy();changed_lower[9]=1.2
        with patch.object(reduced,'LO',changed_lower):
            changed_prior_source=build_reduced_transfer_graph(2)
            check('changed model reference cannot inherit fixed theorem constants',
                  compiler.compile_center_extension(changed_prior_source)['status']=='unresolved')
        for kind in ('equation','guard','prior','output','clock','bounds'):
            bad=deepcopy(graph)
            if kind=='equation':bad.equalities.pop(0)
            elif kind=='guard':bad.inequalities.pop(0)
            elif kind=='prior':bad.priors.pop()
            elif kind=='output':bad.output_indices[0]=list(reversed(bad.output_indices[0]))
            elif kind=='clock':bad.dt=F(1,19)
            else:bad.rational_bounds[9]=(F(1),F(2))
            check('actual source mutation rejected: '+kind,
                  compiler.compile_center_extension(bad)['status']=='unresolved'
                  and not compiler.verify_center_extension(bad,compiled))
        for kind in ('gain_literal','output_index','row_mapping','root_floor','existence','fingerprint'):
            bad=deepcopy(compiled)
            if kind=='gain_literal':
                j=next(j for j,n in enumerate(bad['dag'].nodes) if n.op=='constant' and n.value==g)
                nodes=list(bad['dag'].nodes);nodes[j]=replace(nodes[j],value=F(3,2))
                bad['dag']=replace(bad['dag'],nodes=tuple(nodes))
            elif kind=='output_index':
                outputs=list(bad['dag'].outputs);outputs[0]=(outputs[0][0],0)
                bad['dag']=replace(bad['dag'],outputs=tuple(outputs))
            elif kind=='row_mapping':bad['declaration']['row_keys']=((1,1),)
            elif kind=='root_floor':bad['declaration']['required_normalized_root_margins']=(0,F(1,2),F(1,2))
            elif kind=='existence':bad['physical_existence_proved']=True
            else:bad['fingerprint']='forged'
            check('reported DAG or certificate mutation rejected: '+kind,
                  not compiler.verify_center_extension(graph,bad))
        check('source graph remains exactly unchanged after all compilation',compiler._fingerprint(graph)==original)

    paths=('risley_lattice/center_extension_compiler_2026_09_27.py',
           'risley_lattice/center_expression_arithmetic_2026_09_27.py',
           'risley_lattice/reduced_transfer_graph.py',
           'risley_lattice/output_transmission_margins_2026_09_27.py',
           'risley_lattice/output_transmission_refinement_2026_09_27.py',
           'paper/CENTER_EXTENSION_COMPILER_2026_09_27.md',
           'paper/CENTER_EXTENSION_SOURCE_SPEC_2026_09_27.md',
           'paper/CENTER_EXTENSION_COMPILER_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/center_extension_compiler_independent_audit_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,independent_compiler_audit=True,
                symbolic_graph_samples=2,optical_expression_programs_evaluated=0,
                optical_states=0,optical_observations=0,optical_forward_calls=0,
                optical_graph_contractions=0,physical_existence_claimed=False,
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/center_extension_compiler_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'compiler structure/source checks; all optical evaluators blocked')


if __name__=='__main__':main()
