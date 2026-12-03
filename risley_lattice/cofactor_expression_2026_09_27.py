"""Generic correlated five-row cofactor programs with exact collection.

Original DAG nodes remain an unchanged prefix, including canceled domains.
Only polynomial identities in exact DAG atoms are used; no inverse/root
identity or branch choice is introduced. Numerical use is generic here.
"""
from collections.abc import Mapping
from fractions import Fraction as F
from itertools import permutations,groupby

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from .poly_dual import exact_rational as q

SCHEMA='risley.correlated_cofactor_expression.v1'
OUTPUT_NAMES=dict(cofactors=tuple(f'cofactor:v:{i}' for i in range(5)),
    center='cofactor:C',error='cofactor:E',
    positive='cofactor:positive_surplus',negative='cofactor:negative_surplus')
_POLY_OPS={'constant','add','neg','mul','square'}


class _Limit(Exception):pass


def _canonical(value):
    if isinstance(value,arithmetic.ExpressionDAG):
        return {'expression_dag':arithmetic._dag_data(arithmetic._normalize_dag(value))}
    if isinstance(value,Mapping):
        if any(not isinstance(k,str) for k in value):raise ValueError('String certificate keys required')
        return {k:_canonical(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_canonical(v) for v in value]
    return value


def _hash(value):return arithmetic._digest(_canonical(value))


def _settings(max_nodes,max_terms,max_source_terms,max_polynomial_operations,max_rational_bits,max_degree):
    values=dict(max_nodes=max_nodes,max_terms=max_terms,max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations,max_rational_bits=max_rational_bits,max_degree=max_degree)
    if any(type(v) is not int or v<0 for v in values.values()) or max_rational_bits<1:
        raise ValueError('Nonnegative integer caps and positive rational bit cap required')
    return values


def _context(dag,row_outputs,targets,allowances,affine_box,support,profile_threshold,formal_data):
    source=arithmetic._normalize_dag(dag);out=dict(source.outputs)
    rows=tuple((beta,tuple(A)) for beta,A in row_outputs)
    if not rows or any(len(A)!=4 for _,A in rows) or any(not isinstance(n,str) or n not in out for b,A in rows for n in (b,)+A):
        raise ValueError('Rows need one actual beta output and four actual column outputs')
    box=tuple(tuple(map(q,p)) for p in affine_box)
    if len(box)!=4 or any(len(p)!=2 or p[0]>p[1] for p in box):raise ValueError('Four ordered affine intervals required')
    selected=tuple(support)
    if len(selected)!=5 or any(type(i) is not int or not 0<=i<len(rows)+4 for i in selected) or len(set(selected))!=5:
        raise ValueError('Five distinct ordered augmented row indices required')
    threshold=q(profile_threshold)
    if threshold<0 or type(formal_data) is not bool:raise ValueError('Nonnegative threshold and Boolean formal_data required')
    if formal_data:
        if targets is not None or allowances is not None:raise ValueError('Formal data mode requires uninstantiated targets and allowances')
        y=eta=None
    else:
        if targets is None:raise ValueError('Concrete targets required outside formal data mode')
        y=tuple(map(q,targets));eta=(F(0),)*len(rows) if allowances is None else tuple(map(q,allowances))
        if len(y)!=len(rows) or len(eta)!=len(rows) or any(e<0 for e in eta):raise ValueError('Aligned targets and nonnegative row allowances required')
    target_names=tuple(f'cofactor:target:{i}' for i in range(len(rows))) if formal_data else ()
    allowance_names=tuple(f'cofactor:allowance:{i}' for i in range(len(rows))) if formal_data else ()
    if set(target_names+allowance_names)&set(source.input_names):raise ValueError('Reserved formal input name collision')
    names=OUTPUT_NAMES['cofactors']+tuple(OUTPUT_NAMES[k] for k in ('center','error','positive','negative'))
    if set(names)&set(out):raise ValueError('Reserved cofactor output name collision')
    context=dict(source_dag_fingerprint=arithmetic.dag_fingerprint(source),row_outputs=rows,
        targets=y,allowances=eta,affine_box=box,support=selected,profile_threshold=threshold,
        formal_data=formal_data,formal_target_inputs=target_names,formal_allowance_inputs=allowance_names,
        formal_allowance_nonnegative_required=formal_data,source_input_names=source.input_names,
        source_node_count=len(source.nodes),optical_row_count=len(rows),
        augmented_row_count=len(rows)+4,identity_row_indices=tuple(range(len(rows),len(rows)+4)))
    return source,context


class _PolynomialEngine:
    def __init__(self,settings):self.s=settings;self.operations=0;self.fallbacks=[]
    def _tick(self):
        if self.operations>=self.s['max_polynomial_operations']:raise _Limit('polynomial_operation_limit')
        self.operations+=1
    def _check(self,p,limit):
        if len(p)>limit:raise _Limit('polynomial_term_limit')
        for mon,c in p.items():
            if len(mon)>self.s['max_degree']:raise _Limit('polynomial_degree_limit')
            if max(c.numerator.bit_length(),c.denominator.bit_length())>self.s['max_rational_bits']:
                raise _Limit('polynomial_coefficient_bit_limit')
        return p
    def constant(self,c):return {} if c==0 else self._check({():F(c)},self.s['max_terms'])
    def atom(self,i):return {(i,):F(1)}
    def add(self,a,b,limit=None):
        limit=self.s['max_terms'] if limit is None else limit;p=dict(a)
        for mon,c in b.items():
            self._tick();value=p.get(mon,F(0))+c
            if value:p[mon]=value
            else:p.pop(mon,None)
            self._check(p,limit)
        return self._check(p,limit)
    def scale(self,a,c,limit=None):
        return self.multiply(a,self.constant(c),limit)
    def multiply(self,a,b,limit=None):
        limit=self.s['max_terms'] if limit is None else limit;p={}
        for ma,ca in a.items():
            for mb,cb in b.items():
                self._tick()
                if len(ma)+len(mb)>self.s['max_degree']:raise _Limit('polynomial_degree_limit')
                mon=tuple(sorted(ma+mb));value=p.get(mon,F(0))+ca*cb
                if value:p[mon]=value
                else:p.pop(mon,None)
                self._check(p,limit)
        return p
    def source_polynomials(self,nodes,indices):
        # Only polynomial ancestors are expanded; nonpolynomial nodes are atoms.
        needed=set();stack=list(indices)
        while stack:
            i=stack.pop()
            if i in needed:continue
            needed.add(i)
            if nodes[i].op in _POLY_OPS:stack.extend(nodes[i].args)
        cache={}
        for i in sorted(needed):
            n=nodes[i];args=[cache[j] for j in n.args] if n.op in _POLY_OPS else []
            if n.op not in _POLY_OPS:cache[i]=self.atom(i);continue
            try:
                cap=self.s['max_source_terms']
                if n.op=='constant':p=self.constant(n.value)
                elif n.op=='add':p=self.add(*args,limit=cap)
                elif n.op=='neg':p=self.scale(args[0],-1,limit=cap)
                elif n.op=='mul':p=self.multiply(*args,limit=cap)
                elif n.op=='square':p=self.multiply(args[0],args[0],limit=cap)
                cache[i]=self._check(p,cap)
            except _Limit as error:
                if str(error)=='polynomial_operation_limit':raise
                # An exact source value is retained, never a truncated polynomial.
                self.fallbacks.append((i,str(error)));cache[i]=self.atom(i)
        return cache
    def determinant(self,rows):
        result={}
        for perm in permutations(range(4)):
            sign=-1 if sum(perm[i]>perm[j] for i in range(4) for j in range(i+1,4))%2 else 1
            term=self.constant(sign)
            for i,j in enumerate(perm):
                term=self.multiply(term,rows[i][j])
                if not term:break
            result=self.add(result,term)
        return result


class _Emitter:
    def __init__(self,nodes,settings):
        self.nodes=list(nodes);self.intern={n:i for i,n in enumerate(nodes)};self.cap=settings['max_nodes']
    def put(self,op,args=(),value=None):
        node=arithmetic.Node(op,tuple(args),value)
        if node in self.intern:return self.intern[node]
        if len(self.nodes)>=self.cap:raise _Limit('node_limit')
        i=len(self.nodes);self.nodes.append(node);self.intern[node]=i;return i
    def constant(self,c):return self.put('constant',value=F(c))
    def add(self,a,b):return self.put('add',(a,b))
    def neg(self,a):return self.put('neg',(a,))
    def mul(self,a,b):return self.put('square',(a,)) if a==b else self.put('mul',(a,b))
    def power(self,atom,exponent):
        if exponent==1:return atom
        half=self.power(atom,exponent//2);value=self.mul(half,half)
        return self.mul(value,atom) if exponent%2 else value
    def polynomial(self,p):
        terms=[]
        for mon,c in sorted(p.items()):
            factors=[self.power(atom,len(tuple(group))) for atom,group in groupby(mon)]
            if factors:
                term=factors[0]
                for factor in factors[1:]:term=self.mul(term,factor)
                if c==-1:term=self.neg(term)
                elif c!=1:term=self.mul(self.constant(c),term)
            else:term=self.constant(c)
            terms.append(term)
        if not terms:return self.constant(0)
        while len(terms)>1:
            terms=[self.add(terms[i],terms[i+1]) if i+1<len(terms) else terms[i] for i in range(0,len(terms),2)]
        return terms[0]


def compile_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,*,profile_threshold=0,
        formal_data=False,max_nodes=250000,max_terms=4096,max_source_terms=256,
        max_polynomial_operations=200000,max_rational_bits=16384,max_degree=64):
    """Compile one selected five-row necessary band inequality, without division.

    Formal mode appends target/allowance inputs instead of numerical data.
    The original DAG remains an unchanged prefix and all its outputs remain.
    A source-expansion cap uses its exact node as an atom; determinant or final
    collection exhaustion yields no program and an unresolved status.
    """
    settings=_settings(max_nodes,max_terms,max_source_terms,max_polynomial_operations,max_rational_bits,max_degree)
    source,context=_context(dag,row_outputs,targets,allowances,affine_box,support,profile_threshold,formal_data)
    meta=dict(schema=SCHEMA,context=context,settings=settings,output_names=dict(OUTPUT_NAMES),
        physical_existence_proved=False,feasibility_proved=False,all_four_affine_coordinates_retained=True,
        source_domain_preserved=True,source_outputs_preserved=True,selected_support_only=True)
    engine=_PolynomialEngine(settings)
    try:
        if len(source.nodes)>max_nodes:raise _Limit('node_limit')
        emit=_Emitter(source.nodes,settings);inputs=list(source.input_names)
        target_nodes=[];allowance_nodes=[]
        for names,indices in ((context['formal_target_inputs'],target_nodes),(context['formal_allowance_inputs'],allowance_nodes)):
            for name in names:
                indices.append(emit.put('input',value=name));inputs.append(name)
        out=dict(source.outputs);m=context['optical_row_count']
        required=[out[n] for i in context['support'] if i<m for n in (context['row_outputs'][i][0],)+context['row_outputs'][i][1]]
        cache=engine.source_polynomials(emit.nodes,required)
        rows=[];centers=[];radii=[]
        for i in context['support']:
            if i<m:
                beta,A=context['row_outputs'][i];rows.append(tuple(cache[out[n]] for n in A))
                y=engine.atom(target_nodes[i]) if formal_data else engine.constant(context['targets'][i])
                centers.append(engine.add(y,engine.scale(cache[out[beta]],-1)))
                allowance=engine.atom(allowance_nodes[i]) if formal_data else engine.constant(context['allowances'][i])
                radii.append(engine.add(allowance,engine.constant(context['profile_threshold'])))
            else:
                j=i-m;lo,hi=context['affine_box'][j]
                rows.append(tuple(engine.constant(int(k==j)) for k in range(4)))
                centers.append(engine.constant((lo+hi)/2));radii.append(engine.constant((hi-lo)/2))
        v=tuple(engine.scale(engine.determinant(rows[:r]+rows[r+1:]),(-1)**r) for r in range(5))
        C={}
        for weight,center in zip(v,centers):C=engine.add(C,engine.multiply(weight,center))
        vn=tuple(emit.polynomial(p) for p in v);cn=emit.polynomial(C);en=emit.constant(0)
        for weight,radius in zip(vn,radii):
            absolute=emit.put('maximum',(weight,emit.neg(weight)))
            en=emit.add(en,emit.mul(absolute,emit.polynomial(radius)))
        positive=emit.add(cn,emit.neg(en));negative=emit.add(emit.neg(cn),emit.neg(en))
        outputs=source.outputs+tuple(zip(OUTPUT_NAMES['cofactors'],vn))+tuple((OUTPUT_NAMES[k],i) for k,i in (
            ('center',cn),('error',en),('positive',positive),('negative',negative)))
        compiled=arithmetic._normalize_dag(arithmetic.ExpressionDAG(tuple(emit.nodes),tuple(inputs),outputs))
        encode=lambda p:tuple((mon,c) for mon,c in sorted(p.items()))
        result=dict(meta,status='ready',reason=None,dag=compiled,dag_fingerprint=arithmetic.dag_fingerprint(compiled),
            node_count=len(compiled.nodes),polynomials=dict(cofactors=tuple(map(encode,v)),center=encode(C),radii=tuple(map(encode,radii))),
            source_atom_fallbacks=tuple(engine.fallbacks),polynomial_operations=engine.operations)
    except _Limit as error:
        result=dict(meta,status='unresolved',reason=str(error),dag=None,dag_fingerprint=None,node_count=None,
            polynomials=None,source_atom_fallbacks=tuple(engine.fallbacks),polynomial_operations=engine.operations)
    result['program_fingerprint']=_hash(result)
    return result


def verify_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,program,*,profile_threshold=0,formal_data=False):
    try:
        fresh=compile_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,
            profile_threshold=profile_threshold,formal_data=formal_data,**program['settings'])
        return _hash(fresh)==_hash(program)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def evaluate_cofactor_program(dag,inputs,row_outputs,targets,allowances,affine_box,support,*,compiled=None,
        profile_threshold=0,formal_data=False,bits=128,max_nodes=250000,max_operations=1000000,max_rational_bits=16384):
    """Strict whole-box exclusion only; every other outcome retains the box."""
    if compiled is None:compiled=compile_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,
        profile_threshold=profile_threshold,formal_data=formal_data,max_nodes=max_nodes,max_rational_bits=max_rational_bits)
    if not verify_cofactor_program(dag,row_outputs,targets,allowances,affine_box,support,compiled,profile_threshold=profile_threshold,formal_data=formal_data):
        raise ValueError('Cofactor program does not match the actual source and context')
    result=dict(schema=SCHEMA+'.evaluation',compiled=compiled,evaluation=None,status='unresolved',verdict='unresolved',
        reason=compiled['reason'],positive_surplus=None,negative_surplus=None,
        physical_existence_proved=False,feasibility_proved=False,selected_support_only=True)
    if compiled['status']=='ready':
        box=arithmetic._input_box(compiled['dag'],inputs)
        if formal_data and any(box[name][0]<0 for name in compiled['context']['formal_allowance_inputs']):
            result['reason']='formal_allowance_not_nonnegative'
        else:
            evaluated=arithmetic.evaluate_dag(compiled['dag'],inputs,bits=bits,max_nodes=max_nodes,
                max_operations=max_operations,max_rational_bits=max_rational_bits)
            result['evaluation']=evaluated;result['reason']=evaluated['reason']
            if evaluated['status']=='ready':
                outputs=evaluated['output_intervals'];positive=outputs[OUTPUT_NAMES['positive']];negative=outputs[OUTPUT_NAMES['negative']]
                result.update(status='ready',positive_surplus=positive,negative_surplus=negative,
                    verdict='excluded' if positive[0]>0 or negative[0]>0 else 'unresolved')
    result['evaluation_settings']=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,max_rational_bits=max_rational_bits)
    result['result_fingerprint']=_hash(result)
    return result


def verify_cofactor_evaluation(dag,inputs,row_outputs,targets,allowances,affine_box,support,certificate,*,profile_threshold=0,formal_data=False,bits=None):
    try:
        settings=certificate['evaluation_settings']
        if bits is not None and settings['bits']!=bits:return False
        fresh=evaluate_cofactor_program(dag,inputs,row_outputs,targets,allowances,affine_box,support,
            compiled=certificate['compiled'],profile_threshold=profile_threshold,formal_data=formal_data,**settings)
        return _hash(fresh)==_hash(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
