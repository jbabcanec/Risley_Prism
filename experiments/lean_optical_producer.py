"""Untrusted producer of exact-rational Lean optical enclosure proofs.

Generated proofs use only checked arithmetic and the verified expression
semantics. A generated file is NOT a certificate until Lean accepts it.
No float/libm evaluation participates in producing enclosure bounds.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
SCALE = 1 << 192


def ceil(q):
    return -((-q.numerator)//q.denominator)


@dataclass(frozen=True)
class Ball:
    mid: Q
    rad: Q

    @classmethod
    def rounded(cls, mid, rad=Q(0)):
        mid, rad = Q(mid), Q(rad)
        m = Q((mid*SCALE).numerator//(mid*SCALE).denominator, SCALE)
        return cls(m, Q(ceil((rad+abs(mid-m))*SCALE), SCALE))

    @property
    def lo(self): return self.mid-self.rad

    @property
    def hi(self): return self.mid+self.rad

    def __add__(self, other):
        return Ball.rounded(self.mid+other.mid, self.rad+other.rad)

    def __neg__(self): return Ball(-self.mid,self.rad)

    def __mul__(self, other):
        return Ball.rounded(self.mid*other.mid,
            abs(self.mid)*other.rad+abs(other.mid)*self.rad+self.rad*other.rad)

    def inv(self):
        if self.lo <= 0:
            raise ArithmeticError('strict reciprocal guard not established')
        low, high = 1/self.hi, 1/self.lo
        return Ball.rounded((low+high)/2,(high-low)/2)

    def sqrt(self):
        if self.lo <= 0:
            raise ArithmeticError('strict square-root guard not established')
        low = isqrt((self.lo*SCALE*SCALE).numerator//(self.lo*SCALE*SCALE).denominator)
        high = isqrt((self.hi*SCALE*SCALE).numerator//(self.hi*SCALE*SCALE).denominator)
        if Q(high*high,SCALE*SCALE) < self.hi:
            high += 1
        # Keeping the half-grid midpoint preserves the lower-root certificate.
        return Ball(Q(low+high,2*SCALE),Q(high-low,2*SCALE))


def trig_certificate(value, halves=48):
    t=Q(value)/(1<<halves)
    if abs(t)>1:
        raise ArithmeticError('small-angle seed range exceeded')
    s=Ball.rounded(t-t**3/6,abs(t)**5/100)
    c=Ball.rounded(1-t*t/2,abs(t)**4*Q(5,96))
    seed_s,seed_c=s,c
    steps=[]
    for _ in range(halves):
        ss,cc,sc=s*s,c*c,s*c
        negative=-ss
        s,c=sc+sc,cc+negative
        steps.append((ss,cc,sc,negative,s,c))
    return seed_s,seed_c,steps,s,c


@dataclass
class Node:
    operation: str
    operands: tuple
    ball: Ball
    trig: int | None = None


class Graph:
    def __init__(self, box):
        self.box=box
        self.nodes=[]
        self.cache={}
        self.trigs=[]
        self.trig_cache={}
        self.derivatives={}

    def node(self,op,*args):
        key=(op,)+args
        if key in self.cache:
            return self.cache[key]
        tr=None
        if op=='rat': b=Ball(Q(args[0]),Q(0))
        elif op=='var': b=self.box[args[0]]
        elif op=='pi': b=Ball(Q(3141592653589793238465,10**21),Q(6,10**21))
        else:
            a=self.nodes[args[0]].ball
            if op=='add': b=a+self.nodes[args[1]].ball
            elif op=='mul': b=a*self.nodes[args[1]].ball
            elif op=='neg': b=-a
            elif op=='inv': b=a.inv()
            elif op=='sqrt': b=a.sqrt()
            elif op in ('sin','cos'):
                if a.mid not in self.trig_cache:
                    self.trig_cache[a.mid]=len(self.trigs)
                    self.trigs.append((a.mid,trig_certificate(a.mid)))
                tr=self.trig_cache[a.mid]
                ref=self.trigs[tr][1][3 if op=='sin' else 4]
                b=Ball.rounded(ref.mid,ref.rad+a.rad)
            else: raise ValueError(op)
        result=len(self.nodes)
        self.nodes.append(Node(op,args,b,tr))
        self.cache[key]=result
        return result

    def zero(self,a): return self.nodes[a].operation=='rat' and self.nodes[a].operands[0]==0
    def one(self,a): return self.nodes[a].operation=='rat' and self.nodes[a].operands[0]==1
    def add(self,a,b): return b if self.zero(a) else a if self.zero(b) else self.node('add',a,b)
    def mul(self,a,b):
        if self.zero(a) or self.zero(b): return self.node('rat',Q(0))
        return b if self.one(a) else a if self.one(b) else self.node('mul',a,b)
    def neg(self,a): return a if self.zero(a) else self.node('neg',a)

    def diff(self,a,j):
        if (a,j) in self.derivatives: return self.derivatives[a,j]
        node=self.nodes[a]; op=node.operation; args=node.operands
        if op in ('rat','pi'): d=self.node('rat',Q(0))
        elif op=='var': d=self.node('rat',Q(int(args[0]==j)))
        elif op=='add': d=self.add(self.diff(args[0],j),self.diff(args[1],j))
        elif op=='neg': d=self.neg(self.diff(args[0],j))
        elif op=='mul':
            u,v=args
            d=self.add(self.mul(u,self.diff(v,j)),self.mul(v,self.diff(u,j)))
        elif op=='inv':
            u=args[0]
            coefficient=self.node('neg',self.node('inv',self.node('mul',u,u)))
            d=self.mul(coefficient,self.diff(u,j))
        elif op=='sqrt':
            u=args[0]
            coefficient=self.node('inv',self.node('mul',self.node('rat',Q(2)),a))
            d=self.mul(coefficient,self.diff(u,j))
        elif op=='sin': d=self.mul(self.node('cos',args[0]),self.diff(args[0],j))
        elif op=='cos': d=self.mul(self.node('neg',self.node('sin',args[0])),self.diff(args[0],j))
        else: raise ValueError(op)
        self.derivatives[a,j]=d
        return d

    def axis(self,P,sample,axis):
        c=lambda v:self.node('rat',Q(v))
        v=lambda j:self.node('var',j)
        add=lambda a,b:self.node('add',a,b)
        mul=lambda a,b:self.node('mul',a,b)
        sub=lambda a,b:add(a,self.node('neg',b))
        div=lambda a,b:mul(a,self.node('inv',b))
        sq=lambda a:mul(a,a)
        root=lambda a:self.node('sqrt',a)
        deg=mul(self.node('pi'),c(Q(1,180)))
        beam=mul(deg,v(4*P+2+axis))
        tangent=div(self.node('sin',beam),self.node('cos',beam))
        position=add(v(4*P+4+axis),mul(c(6),tangent))
        for i in range(P):
            phase=add(mul(mul(c(2),self.node('pi')),mul(v(i),c(Q(sample,20)))),mul(deg,v(2*P+i)))
            tilt=mul(self.node('sin',mul(deg,v(P+i))),self.node('cos' if axis==0 else 'sin',phase))
            incoming=div(tangent,root(add(c(1),sq(tangent))))
            B=root(sub(sq(v(3*P+i)),sq(incoming)))
            w=root(sub(c(1),sq(tilt)))
            q=add(mul(incoming,w),mul(B,tilt))
            R=root(sub(c(1),sq(q)))
            vertical=add(mul(R,w),mul(q,tilt))
            face=sub(mul(B,w),mul(incoming,tilt))
            tangent=div(sub(mul(q,w),mul(R,tilt)),vertical)
            gain=div(mul(B,R),mul(vertical,face))
            position=add(mul(gain,add(position,div(mul(c(3),incoming),B))),
                         mul(v(4*P if i==P-1 else 4*P+1),tangent))
        return position


def rat(q):
    q=Q(q)
    return str(q.numerator) if q.denominator==1 else f'({q.numerator}/{q.denominator})'


def ball(b): return f'⟨{rat(b.mid)}, {rat(b.rad)}⟩'


def emit(graph,P,sample,axis,root,order,path,split=0,shared_derivatives=False):
    n=len(graph.box)
    namespace='Risley.'+path.stem
    lines=['import Risley.OpticalEnclosure','import Risley.PrismChain',
           'import Mathlib.Tactic.FinCases\nimport Mathlib.Data.Fin.VecNotation','namespace '+namespace,
           'open Risley.OpticalExpr Risley.RationalEnclosure Risley.OpticalEnclosure',
           'set_option maxRecDepth 100000','set_option maxHeartbeats 0',
           'set_option linter.style.longLine false','set_option linter.style.setOption false',
           f'def box : Fin {n} → Ball := !['+', '.join(ball(b) for b in graph.box)+']']
    for i,(x,data) in enumerate(graph.trigs):
        ss,cc,steps,_,_=data
        lines += [f'def t{i} : TrigCertificate where',f'  seedSine := {ball(ss)}',
                  f'  seedCosine := {ball(cc)}','  steps := ['+',\n    '.join(
                      '⟨'+', '.join(ball(b) for b in step)+'⟩' for step in steps)+']',
                  f'theorem ht{i} : t{i}.check {rat(x)} = true := by decide +kernel']
    for i,node in enumerate(graph.nodes):
        op,args,b=node.operation,node.operands,node.ball
        if op=='var':
            expr=f'.var ⟨{args[0]}, by decide⟩'
            proof=f'Certified.input (box := box) (⟨{args[0]}, by decide⟩ : Fin {n})'
        elif op=='rat': expr=f'.rat {rat(args[0])}'; proof=f'.rational {rat(args[0])}'
        elif op=='pi': expr='.pi'; proof='Certified.pi (box := box)'
        else:
            expr='.'+op+' '+' '.join(f'e{j}' for j in args)
            if op in ('sin','cos'):
                proof=f'.{op} b{i} t{node.trig} h{args[0]} ht{node.trig} (by decide +kernel)'
            else:
                proof=f'.{op} b{i} '+' '.join(f'h{j}' for j in args)+' (by decide +kernel)'
                if op=='sqrt': proof+=' (by decide +kernel)'
        ball_expr=(f'box ⟨{args[0]}, by decide⟩' if op=='var' else 'piBall' if op=='pi' else ball(b))
        lines += [f'def e{i} : Expr {n} := {expr}',f'def b{i} : Ball := {ball_expr}',
                  f'theorem h{i} : Certified box e{i} b{i} := {proof}']
    if shared_derivatives:
        # Reuse the derivative DAG in the proof too. Whole-expression reduction
        # expands a shared three-prism graph into a very large expression tree.
        # Each lemma below checks one constructor and previously checked children.
        for (source,j),target in graph.derivatives.items():
            node=graph.nodes[source];op=node.operation;args=node.operands
            idx=f'⟨{j}, by decide⟩'
            if op in ('rat','pi','var'):
                body='by with_unfolding_all rfl'
            else:
                child=lambda a:f'derivative_{a}_{j}'
                if op=='add': equality=f'congrArg₂ Expr.smartAdd {child(args[0])} {child(args[1])}'
                elif op=='neg': equality=f'congrArg Expr.smartNeg {child(args[0])}'
                elif op=='mul':
                    u,v=args
                    equality=f'congrArg₂ Expr.smartAdd (congrArg (Expr.smartMul e{u}) {child(v)}) (congrArg (Expr.smartMul e{v}) {child(u)})'
                else:
                    u=args[0]
                    coefficient={'inv':f'(.neg (.inv (.mul e{u} e{u})))',
                                 'sqrt':f'(.inv (.mul (.rat 2) (.sqrt e{u})))',
                                 'sin':f'(.cos e{u})','cos':f'(.neg (.sin e{u}))'}[op]
                    equality=f'congrArg (Expr.smartMul {coefficient}) {child(u)}'
                body=f'({equality}).trans (by with_unfolding_all rfl)'
            lines += [f'theorem derivative_{source}_{j} : e{source}.diff {idx} = e{target} := {body}']
    lines += [f'theorem model_identity : e{root} = Risley.PrismChain.axisExpr {P} {sample} ⟨{axis}, by decide⟩ := by with_unfolding_all rfl',
              f'theorem optical_enclosure : Certified box (Risley.PrismChain.axisExpr {P} {sample} ⟨{axis}, by decide⟩) b{root} := by',
              f'  rw [← model_identity]; exact h{root}']
    if order:
        for j in range(n):
            d=graph.derivatives[root,j]
            proof=f'derivative_{root}_{j}'if shared_derivatives else 'by with_unfolding_all rfl'
            lines += [f'theorem gradient_identity_{j} : e{root}.diff ⟨{j}, by decide⟩ = e{d} := {proof}']
            if order==2:
                for k in range(n):
                    h=graph.derivatives[d,k]
                    proof=f'derivative_{d}_{k}'if shared_derivatives else 'by with_unfolding_all rfl'
                    lines += [f'theorem hessian_identity_{j}_{k} : e{d}.diff ⟨{k}, by decide⟩ = e{h} := {proof}']
        lines += [f'def gradientBalls : Fin {n} → Ball := !['+', '.join(f'b{graph.derivatives[root,j]}' for j in range(n))+']',
                  f'theorem gradient_enclosures : ∀ j, Certified box ((Risley.PrismChain.axisExpr {P} {sample} ⟨{axis}, by decide⟩).diff j) (gradientBalls j) := by',
                  '  rw [← model_identity]', '  intro j', '  fin_cases j']
        for j in range(n):
            lines += [f'  · rw [gradient_identity_{j}]; exact h{graph.derivatives[root,j]}']
        if order==2:
            lines += [f'def hessianBalls : Fin {n} → Fin {n} → Ball := !['+',\n  '.join(
                '!['+', '.join(f'b{graph.derivatives[graph.derivatives[root,j],k]}' for k in range(n))+']' for j in range(n))+']']
            for j in range(n):
                lines += [f'theorem hessian_row_{j} : ∀ k, Certified box (((Risley.PrismChain.axisExpr {P} {sample} ⟨{axis}, by decide⟩).diff ⟨{j}, by decide⟩).diff k) (hessianBalls ⟨{j}, by decide⟩ k) := by',
                    '  rw [← model_identity]', '  intro k', '  fin_cases k']
                for k in range(n):
                    lines += [f'  · rw [gradient_identity_{j}, hessian_identity_{j}_{k}]; exact h{graph.derivatives[graph.derivatives[root,j],k]}']
            lines += [f'theorem hessian_enclosures : ∀ j k, Certified box (((Risley.PrismChain.axisExpr {P} {sample} ⟨{axis}, by decide⟩).diff j).diff k) (hessianBalls j k) := by',
                      '  intro j', '  fin_cases j']
            lines += [f'  · exact hessian_row_{j}'for j in range(n)]
    lines += ['#print axioms optical_enclosure','end '+namespace]
    path.parent.mkdir(parents=True,exist_ok=True)
    if not split:
        path.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
        return
    # Import boundaries release elaborator caches; proofs remain kernel checked.
    # Every part shares a namespace, so the final facade has the same API.
    header=lines[:9]
    body=[]
    for line in lines[9:-1]:
        if line.startswith('  '): body[-1]+='\n'+line
        else: body.append(line)
    parts=[]
    for start in range(0,len(body),split):
        part=path.with_name(path.stem+f'Part{len(parts):03d}.lean')
        imports=(header[:3] if not parts else [f'import Risley.{parts[-1].stem}'])
        options=header[3:9]
        part.write_text('\n\n'.join(imports+options+body[start:start+split]+['end '+namespace])+'\n',encoding='utf-8')
        parts.append(part)
    path.write_text(f'import Risley.{parts[-1].stem}\n#print axioms {namespace}.optical_enclosure\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',type=Path,default=ROOT/'experiments/results/poc2_2026_09_29/hardware_wide.json')
    p.add_argument('--sample',type=int,default=0)
    p.add_argument('--axis',type=int,choices=(0,1),default=0)
    p.add_argument('--order',type=int,choices=(0,1,2),default=0)
    p.add_argument('--point',action='store_true')
    p.add_argument('--shared-derivatives',action='store_true')
    p.add_argument('--split',type=int,default=0,help='maximum declarations per generated module')
    p.add_argument('--output',type=Path,default=ROOT/'formal/Risley/GeneratedOpticalTrace.lean')
    args=p.parse_args()
    spec=json.loads(args.hardware.read_text())
    center,radii=spec['center'],spec['radii']; P=(len(center)-6)//4
    assert len(center)==4*P+6 and len(radii)==len(center)
    box=[Ball(Q(c),Q(0 if args.point else r)) for c,r in zip(center,radii)]
    graph=Graph(box); root=graph.axis(P,args.sample,args.axis)
    if args.order:
        grad=[graph.diff(root,j) for j in range(len(center))]
        if args.order==2:
            for j,d in enumerate(grad):
                for k in range(len(center)): graph.diff(d,k)
    emit(graph,P,args.sample,args.axis,root,args.order,args.output,args.split,args.shared_derivatives)
    print(json.dumps(dict(path=str(args.output),nodes=len(graph.nodes),trig_certificates=len(graph.trigs),
                         output_midpoint=str(graph.nodes[root].ball.mid),
                         output_radius=str(graph.nodes[root].ball.rad),
                         status='GENERATED_NOT_YET_LEAN_CHECKED')))


if __name__=='__main__': main()
