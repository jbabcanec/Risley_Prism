"""Experimental native-trigonometric exterior query for dReal.

Every mathematical independent-axis competitor extends this query by choosing
the true pi in its rigorous rational enclosure. Thus UNSAT excludes the selected
native exterior. Delta-SAT is not a physical witness or a recovery certificate.
All optical expressions are exact define-fun abbreviations, not free variables.
"""
from fractions import Fraction as F
from functools import lru_cache
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.exact_native_accuracy import pi_bounds
from risley_lattice.exact_prior import export_prior, NATIVE_NAMES
from risley_lattice.optical_margin_sharpening_2026_09_27 import (
    OUTER_U_ABS,OUTER_T_LOWER,OUTER_GLASS_SLOPE,OUTER_SLOPE_CAP,GAIN_CAP)
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude


def exact(value):
    if isinstance(value,bool) or not isinstance(value,(int,float,F)):
        raise ValueError('Expected finite stored numeric value or exact Fraction')
    return F(value)


def rational(value):
    """Exact finite decimal, avoiding dReal's bounded integer token parser.

    Pinned dReal sends decimal tokens through StringToInterval, enclosing a
    nondyadic decimal instead of silently selecting its nearest binary64.
    """
    value=exact(value);n,d=value.numerator,value.denominator
    twos=fives=0
    while d%2==0:d//=2;twos+=1
    while d%5==0:d//=5;fives+=1
    if d!=1:raise ValueError('SMT constants must have finite exact decimals')
    places=max(twos,fives)
    integer=abs(n)*2**(places-twos)*5**(places-fives)
    if places:
        digits=str(integer).rjust(places+1,'0')
        text=digits[:-places]+'.'+digits[-places:]
    else:text=str(integer)+'.0'
    return f'(- {text})' if n<0 else text


def pair(value):
    value=exact(value)
    return [value.numerator,value.denominator]


@lru_cache(maxsize=8)
def pi_enclosure(bits=80):
    if type(bits) is not int or not 32<=bits<=256:
        raise ValueError('Pi precision must be 32..256 bits')
    scale=1<<(bits+2)
    for terms in (8,16,32,64,128,256):
        lo,hi=pi_bounds(terms)
        outer=(F((lo*scale).__floor__(),scale),F((hi*scale).__ceil__(),scale))
        if outer[1]-outer[0]<=F(1,1<<bits):
            return outer,terms
    raise RuntimeError('Pi enclosure term budget exhausted')


class DAG:
    def __init__(self):
        self.rows=[];self.cache={};self.guards=[];self.known_bounds={}
    def bound(self,name,lo,hi,label):
        lo,hi=F(lo),F(hi)
        if name in self.known_bounds:
            old=self.known_bounds[name];lo=max(lo,old['lower']);hi=min(hi,old['upper'])
        if lo>hi:raise AssertionError('Inconsistent necessary node bounds')
        self.known_bounds[name]=dict(lower=lo,upper=hi,label=label)
        return name
    def op(self,op,*children):
        children=tuple(str(c) for c in children)
        if op in ('+','*') and len(children)==1:
            return children[0]
        key=(op,children)
        if key not in self.cache:
            name=f'e{len(self.rows)}'
            self.cache[key]=name
            self.rows.append(dict(name=name,op=op,children=children))
        return self.cache[key]
    def add(self,*a):return self.op('+',*a)
    def mul(self,*a):return self.op('*',*a)
    def sub(self,a,b):return self.op('-',a,b)
    def div(self,a,b):return self.op('/',a,b)
    def square(self,a):return self.mul(a,a)
    def guard(self,relation,left,right='0',label=None):
        self.guards.append(dict(relation=relation,left=left,right=right,label=label))
    def positive_root(self,radicand,label):
        # This explicit domain/strict-physical assertion accompanies EVERY sqrt.
        self.guard('>',radicand,label=label+':positive_radicand')
        root=self.op('sqrt',radicand)
        self.guard('>',root,label=label+':positive_root')
        return root


def node_enclosures(g,physical_bounds,pi_bounds_,degree_bounds,bits=64):
    """Exact elementary interval propagation plus proved original-prior caps."""
    grid=1<<bits
    def outer(a,b):return F((a*grid).__floor__(),grid),F((b*grid).__ceil__(),grid)
    values=dict(zip(NATIVE_NAMES,physical_bounds));values['pi_aux']=pi_bounds_;values['degree_aux']=degree_bounds
    def value(name):
        if name in values:return values[name]
        q=-F(name[3:-1]) if name.startswith('(- ') else F(name)
        return q,q
    def mul(a,b):
        corners=[x*y for x in a for y in b]
        return min(corners),max(corners)
    def root(q,upper):
        q=max(F(0),q);scaled=q.numerator*grid*grid
        a=math.isqrt(scaled//q.denominator)
        if upper and a*a*q.denominator<scaled:a+=1
        return F(a,grid)
    enclosures=[]
    for row in g.rows:
        args=[value(c) for c in row['children']];op=row['op']
        if op=='+':lo,hi=sum(a for a,b in args),sum(b for a,b in args)
        elif op=='*':
            lo=hi=F(1)
            for a in args:lo,hi=mul((lo,hi),a)
        elif op=='-':lo,hi=args[0][0]-args[1][1],args[0][1]-args[1][0]
        elif op=='/':
            (a,b),(c,d)=args
            if c<=0<=d:raise ArithmeticError('Unbounded denominator: '+row['name'])
            lo,hi=mul((a,b),(1/d,1/c))
        elif op in ('sin','cos'):lo,hi=-F(1),F(1)
        elif op=='tan':
            known=g.known_bounds.get(row['name'])
            if known is None:raise ArithmeticError('Missing tangent chart bound')
            lo,hi=known['lower'],known['upper']
        elif op=='sqrt':
            a,b=args[0]
            if b<0:raise ArithmeticError('Empty real square-root domain')
            lo,hi=root(a,False),root(b,True)
        else:raise ValueError('Unsupported interval operation')
        known=g.known_bounds.get(row['name'])
        if known is not None:lo,hi=max(lo,known['lower']),min(hi,known['upper'])
        if lo>hi:raise ArithmeticError('Empty known node enclosure: '+row['name'])
        lo,hi=outer(lo,hi);values[row['name']]=(lo,hi)
        enclosures.append(dict(name=row['name'],lower=lo,upper=hi,
            additional_theorem=None if known is None else known['label']))
    return enclosures


def build_query(record,candidate,*,indices=None,side=None,tolerance=F(1,1000),pi_bits=80,encoding='unary',margin_bounds=False):
    if encoding not in ('unary','equality'):
        raise ValueError('Encoding must be unary or equality')
    if type(margin_bounds) is not bool:raise ValueError('margin_bounds must be boolean')
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':
        raise ValueError('Independent-axis ideal k/20 record required')
    y=tuple(tuple(exact(v) for v in row) for row in record['positions'])
    if not y or any(len(row)!=2 for row in y):
        raise ValueError('Nonempty two-coordinate observations required')
    eta=exact(record['eta']);tau=exact(tolerance)
    if eta<0 or tau<=0:raise ValueError('Nonnegative allowance and positive tolerance required')
    x=tuple(exact(v) for v in candidate)
    prior=export_prior()
    if len(x)!=18:raise ValueError('Eighteen native candidate coordinates required')
    for v,row in zip(x,prior['coordinates']):
        lo,hi=(F(*p) for p in row['native_interval'])
        if not lo<=v<=hi:raise ValueError('Candidate outside original prior')
    indices=tuple(range(len(y))) if indices is None else tuple(indices)
    if not indices or len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<len(y) for k in indices):
        raise ValueError('Distinct valid sample indices required')
    if side is not None:
        if not isinstance(side,(tuple,list)) or len(side)!=2 or type(side[0]) is not int or not 0<=side[0]<18 or side[1] not in ('lower','upper'):
            raise ValueError('Side must be (native index, lower/upper)')
        side=tuple(side)
    g=DAG();pi='pi_aux';(pilo,pihi),terms=pi_enclosure(pi_bits)
    g.guard('>=',pi,rational(pilo),'pi:lower')
    g.guard('<=',pi,rational(pihi),'pi:upper')
    for row in prior['coordinates']:
        name=row['native_name'];lo,hi=(F(*p) for p in row['native_interval'])
        g.guard('>=',name,rational(lo),name+':native_lower')
        g.guard('<=',name,rational(hi),name+':native_upper')
    # Avoid symbolic division by180: dReal's simplifier may form rounded1/180.
    # Exact equality fixes the new auxiliary; bounds keep its search bounded.
    degree='degree_aux';degree_scale=1<<(pi_bits+2)
    degree_bounds=(F((pilo/F(180)*degree_scale).__floor__(),degree_scale),
                   F((pihi/F(180)*degree_scale).__ceil__(),degree_scale))
    g.guard('>=',degree,rational(degree_bounds[0]),'degree:lower')
    g.guard('<=',degree,rational(degree_bounds[1]),'degree:upper')
    g.guard('=',g.mul('180',degree),pi,'degree:exact_relation')
    wedge=[];normal=[];glass_squared=[]
    for j in range(3):
        angle=g.mul(NATIVE_NAMES[3+j],degree)
        halfpi=g.div(pi,'2')
        g.guard('>',angle,g.sub('0',halfpi),f'wedge{j}:tan_lower')
        g.guard('<',angle,halfpi,f'wedge{j}:tan_upper')
        a=g.bound(g.op('tan',angle),-F(1,3),F(1,3),'original_wedge_outer_cap');wedge.append(a)
        normal.append(g.bound(g.positive_root(g.add('1',g.square(a)),f'wedge{j}:normal'),
                              1,F(211,200),'normal_norm_outer_cap'))
        glass_squared.append(g.square(NATIVE_NAMES[9+j]))
    beams=[]
    for axis in range(2):
        angle=g.mul(NATIVE_NAMES[14+axis],degree)
        g.guard('>',angle,g.sub('0',halfpi),f'beam{axis}:tan_lower')
        g.guard('<',angle,halfpi,f'beam{axis}:tan_upper')
        slope=g.bound(g.op('tan',angle),-F(1,2),F(1,2),'original_beam_outer_cap')
        beam_norm=g.bound(g.positive_root(g.add('1',g.square(slope)),f'beam{axis}:norm'),
                          1,F(28,25),'beam_norm_outer_cap')
        transverse=g.bound(g.div(slope,beam_norm),-F(4473,10000),F(4473,10000),'beam_unit_horizontal_outer_cap')
        position=g.bound(g.add(NATIVE_NAMES[16+axis],g.mul('6',slope)),-8,8,'initial_position_cap')
        beams.append((transverse,position))
    outputs={}
    for k in indices:
        rotors=[]
        for j in range(3):
            angle=g.add(g.mul(pi,NATIVE_NAMES[j],rational(F(k,10))),
                        g.mul(NATIVE_NAMES[6+j],degree))
            rotors.append((g.mul(wedge[j],g.op('cos',angle)),
                           g.mul(wedge[j],g.op('sin',angle))))
        sample=[]
        for axis in range(2):
            transverse,position=beams[axis]
            position_cap=F(8)
            root_margins=exit_margins_from_amplitude(abs(y[k][axis])+eta)
            for j in range(3):
                label=f'axis{axis}:sample{k}:prism{j}'
                u,w=rotors[j] if axis==0 else tuple(reversed(rotors[j]))
                q=g.bound(g.positive_root(g.add('1',g.square(w)),label+':effective_normal'),
                          1,F(211,200),'effective_normal_outer_cap')
                # Flat air-to-glass entry: glass unit ray is (x/n,B/n).
                B=g.bound(g.positive_root(g.sub(glass_squared[j],g.square(transverse)),label+':entry'),
                          (F(61,50),F(97,100),F(167,200))[j],F(1801,1000),'entry_root_original_prior')
                A=g.bound(g.div(g.add(g.mul(q,transverse),g.mul(u,B)),normal[j]),-1,1,'strict_exit_root_domain')
                root_lower=(F(213,1000),root_margins['second_E_lower'],root_margins['third_E_lower'])[j]/F(211,200)
                E=g.bound(g.positive_root(g.sub('1',g.square(A)),label+':exit'),
                          root_lower,1,'normalized_exit_root_prior_and_observation_margin')
                outgoing_x=g.bound(g.div(g.sub(g.mul(q,A),g.mul(u,E)),normal[j]),
                    -OUTER_U_ABS[j],OUTER_U_ABS[j],'outgoing_unit_horizontal_original_prior')
                outgoing_z=g.bound(g.div(g.add(g.mul(u,A),g.mul(q,E)),normal[j]),
                    OUTER_T_LOWER[j],1,'outgoing_unit_vertical_original_prior')
                g.guard('>',outgoing_z,label=label+':forward')
                # Tilted-face intersection. D may have either sign, never zero.
                D=g.bound(g.sub(g.mul(q,B),g.mul(u,transverse)),F(83,100),F(19,10),'intersection_original_prior')
                g.guard('!=',D,label=label+':intersection')
                before_cap=position_cap+3*OUTER_GLASS_SLOPE[j]
                exit_cap=before_cap/(1-F(1,3)*OUTER_GLASS_SLOPE[j])
                exit_position=g.bound(g.div(g.mul(q,g.add(g.mul(B,position),g.mul('3',transverse))),D),
                                      -exit_cap,exit_cap,'tilted_exit_position_from_glass_slope')
                face_slope=g.bound(g.div(u,q),-F(1,3),F(1,3),'effective_face_slope_outer_cap')
                distance='d_W' if j==2 else 'gap'
                step=g.sub(distance,g.mul(face_slope,exit_position))
                outgoing_slope=g.bound(g.div(outgoing_x,outgoing_z),-OUTER_SLOPE_CAP[j],OUTER_SLOPE_CAP[j],
                                       'outgoing_slope_original_prior')
                position_cap=GAIN_CAP[j]*before_cap+(200 if j==2 else 15)*OUTER_SLOPE_CAP[j]
                position=g.bound(g.add(exit_position,g.mul(step,outgoing_slope)),
                                 -position_cap,position_cap,'next_flat_position_original_prior')
                transverse=outgoing_x
            g.bound(position,y[k][axis]-eta,y[k][axis]+eta,'actual_observation_band')
            sample.append(position)
            g.guard('>=',position,rational(y[k][axis]-eta),f'axis{axis}:sample{k}:observation_lower')
            g.guard('<=',position,rational(y[k][axis]+eta),f'axis{axis}:sample{k}:observation_upper')
        outputs[k]=sample
    clauses=[];sides=[]
    for j,(value,row) in enumerate(zip(x,prior['coordinates'])):
        lo,hi=(F(*p) for p in row['native_interval'])
        for direction,threshold,active,op in (
                ('lower',value-tau,value-tau>lo,'<'),('upper',value+tau,value+tau<hi,'>')):
            if active and (side is None or side==(j,direction)):
                clauses.append(f'({op} {NATIVE_NAMES[j]} {rational(threshold)})')
                sides.append(dict(coordinate=j,direction=direction,threshold=pair(threshold)))
    exterior='false' if not clauses else clauses[0] if len(clauses)==1 else '(or '+' '.join(clauses)+')'
    lines=['(set-logic QF_NRA)']
    lines += [f'(declare-fun {name} () Real)' for name in (*NATIVE_NAMES,pi,degree)]
    defined={row['name'] for row in g.rows}
    def reference(name):return f'({name} 0)' if encoding=='unary' and name in defined else name
    # Nullary define-fun and let introduce equality variables in pinned dReal.
    # A dummy formal forces its actual function-substitution route instead.
    arguments='((unused Real))' if encoding=='unary' else '()'
    lines += [f'(define-fun {r["name"]} {arguments} Real ({r["op"]} {" ".join(reference(c) for c in r["children"])}))' for r in g.rows]
    for r in g.guards:
        left,right=reference(r['left']),reference(r['right'])
        expr=f'(not (= {left} {right}))' if r['relation']=='!=' else f'({r["relation"]} {left} {right})'
        lines.append(f'(assert {expr})')
    enclosures=[]
    if margin_bounds:
        physical_bounds=[tuple(F(*p) for p in row['native_interval']) for row in prior['coordinates']]
        enclosures=node_enclosures(g,physical_bounds,(pilo,pihi),degree_bounds)
        for row in enclosures:
            name=reference(row['name'])
            lines.extend((f'(assert (>= {name} {rational(row["lower"])}))',
                          f'(assert (<= {name} {rational(row["upper"])}))'))
    lines.extend((f'(assert {exterior})','(check-sat)','(exit)'))
    text='\n'.join(lines)+'\n'
    binding=dict(model='independent_axis',clock='ideal_k_over_20',
        observations=[[k,[pair(v) for v in y[k]]] for k in indices],
        full_record_sha256=hashlib.sha256(json.dumps([[pair(v) for v in row] for row in y],separators=(',',':')).encode()).hexdigest(),
        eta=pair(eta),candidate_native=[pair(v) for v in x],native_tolerance=pair(tau),
        selected_side=side,dag_encoding=encoding,margin_bounds=margin_bounds,
        pi_enclosure=[pair(pilo),pair(pihi)],pi_taylor_terms=terms,
        degree_aux_bounds=[pair(v) for v in degree_bounds],degree_relation='180*degree_aux=pi_aux')
    files=[Path(__file__),ROOT/'risley_lattice/exact_native_accuracy.py',ROOT/'risley_lattice/exact_prior.py',ROOT/'risley_lattice/fmodel.py']
    if margin_bounds:
        files.extend(ROOT/'risley_lattice'/name for name in ('optical_margin_sharpening_2026_09_27.py',
            'output_transmission_refinement_2026_09_27.py','output_transmission_margins_2026_09_27.py'))
    return dict(smt2=text,query_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_binding=binding,source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        physical_unknowns=18,physical_parameters_fixed=0,full_original_prior=True,
        free_nonphysical_variables=['pi_aux','degree_aux'],degree_aux_exactly_determined_by_pi=True,
        optical_auxiliaries_are_exact_definitions=True,
        dag_encoding='unary_dummy_function_substitution' if encoding=='unary' else 'nullary_definitions_parsed_as_equality_auxiliaries',
        dreal_optical_equality_auxiliary_count=0 if encoding=='unary' else len(g.rows),
        numeric_constant_encoding='exact finite decimals enclosed by pinned dReal StringToInterval',
        definitions=g.rows,guards=g.guards,outputs=outputs,native_exterior_sides=sides,
        node_enclosures=[dict(row,lower=pair(row['lower']),upper=pair(row['upper'])) for row in enclosures],
        node_enclosure_scope='Necessary original-prior bounds; exact rational interval arithmetic rounded outward to dyadic64',
        empty_selected_exterior=not clauses,global_recovery_proved=False,
        sqrt_domains_explicit=True,nonzero_intersection_signs_retained=not margin_bounds,
        positive_intersection_bound_derived_from_original_prior=margin_bounds,
        interpretation='UNSAT excludes selected original native exterior; delta-SAT is not a physical witness; candidate compatibility is separate')


def evaluate(query,theta,*,return_values=False):
    """Numerical diagnostic of the EMITTED DAG, never a mathematical checker."""
    values=dict(zip(NATIVE_NAMES,map(float,theta)));values['pi_aux']=math.pi;values['degree_aux']=math.pi/180
    def val(name):
        if name in values:return values[name]
        if name.startswith('(/ '):
            a,b=name[3:-1].split();return float(F(int(a),int(b)))
        if name.startswith('(- '):return -val(name[3:-1])
        return float(name)
    for row in query['definitions']:
        args=[val(a) for a in row['children']];op=row['op']
        if op=='+':v=sum(args)
        elif op=='*':v=math.prod(args)
        elif op=='-':v=args[0]-args[1]
        elif op=='/':v=args[0]/args[1]
        else:v={'sqrt':math.sqrt,'sin':math.sin,'cos':math.cos,'tan':math.tan}[op](*args)
        values[row['name']]=v
    outputs={int(k):[val(v) for v in row] for k,row in query['outputs'].items()}
    return dict(outputs=outputs,values=values) if return_values else outputs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',type=Path,default=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json')
    ap.add_argument('--candidate',type=Path,default=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json')
    ap.add_argument('--indices',default='0,1,2,50,100,199')
    ap.add_argument('--side',default='union',help='union or native-index:lower|upper')
    ap.add_argument('--encoding',choices=('unary','equality'),default='unary')
    ap.add_argument('--margin-bounds',action='store_true')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():raise FileExistsError('Preserve prior query evidence')
    record=json.loads(args.record.read_text());candidate=json.loads(args.candidate.read_text())['result']['parameters']
    indices=None if args.indices=='all' else tuple(int(v) for v in args.indices.split(','))
    side=None if args.side=='union' else (int(args.side.split(':')[0]),args.side.split(':')[1])
    query=build_query(record,candidate,indices=indices,side=side,encoding=args.encoding,margin_bounds=args.margin_bounds)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(query['smt2'],encoding='utf-8',newline='\n')
    args.output.with_suffix('.json').write_text(json.dumps({k:v for k,v in query.items() if k not in ('smt2','definitions','guards')},indent=2))
    print(json.dumps(dict(path=str(args.output),bytes=len(query['smt2']),definitions=len(query['definitions']),guards=len(query['guards']),query_sha256=query['query_sha256'])))


if __name__=='__main__':main()
