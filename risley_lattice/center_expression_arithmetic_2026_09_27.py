"""Generic immutable expression DAGs with replayed outward dyadic arithmetic.

There is no optical model or observation interface here. Rational operations,
nonnegative square roots (including zero), and monotone min/max suffice for
the rationally transformed center extension. Trigonometry is deliberately
outside this first interface. The frozen integer DyadicContext is reused.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import json

from .poly_dual import exact_rational as rational
from .validated_arithmetic import Dyadic, DyadicContext

SCHEMA='risley.center_expression_arithmetic.v1'
DEFAULT_MAX_NODES=200000
DEFAULT_MAX_OPERATIONS=200000
DEFAULT_MAX_RATIONAL_BITS=16384
_ARITY={'constant':0,'input':0,'add':2,'neg':1,'mul':2,'reciprocal':1,
        'square':1,'sqrt':1,'minimum':2,'maximum':2}


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple = ()
    value: object = None


@dataclass(frozen=True)
class ExpressionDAG:
    nodes: tuple
    input_names: tuple
    outputs: tuple


@dataclass(frozen=True,eq=False)
class Expr:
    builder: object
    index: int

    def __add__(self,other):return self.builder.add(self,other)
    def __radd__(self,other):return self.builder.add(other,self)
    def __neg__(self):return self.builder.negate(self)
    def __sub__(self,other):return self.builder.add(self,-self.builder._expr(other))
    def __rsub__(self,other):return self.builder.add(other,-self)
    def __mul__(self,other):return self.builder.multiply(self,other)
    def __rmul__(self,other):return self.builder.multiply(other,self)
    def __truediv__(self,other):return self.builder.multiply(self,self.builder.reciprocal(other))
    def __rtruediv__(self,other):return self.builder.multiply(other,self.builder.reciprocal(self))
    def square(self):return self.builder.square(self)
    def sqrt(self):return self.builder.sqrt(self)
    def reciprocal(self):return self.builder.reciprocal(self)
    def __bool__(self):raise TypeError('An expression is symbolic; no numerical branch may be guessed')


class ExpressionBuilder:
    """Mutable construction only; freeze() returns an immutable snapshot.

    Python integers, Fractions and rational strings are exact. Finite floats
    mean their exact stored binary value, never an intended decimal interval.
    """
    def __init__(self):
        self._nodes=[];self._intern={};self._inputs=[]

    def _put(self,op,args=(),value=None):
        node=Node(op,tuple(args),value)
        if node not in self._intern:
            self._intern[node]=len(self._nodes);self._nodes.append(node)
        return Expr(self,self._intern[node])

    def _expr(self,value):
        if isinstance(value,Expr):
            if value.builder is not self or type(value.index) is not int or not 0<=value.index<len(self._nodes):
                raise ValueError('Expression belongs to another builder or has an invalid index')
            return value
        return self.constant(value)

    def input(self,name):
        if not isinstance(name,str) or not name:raise ValueError('A nonempty input name is required')
        if name not in self._inputs:self._inputs.append(name)
        return self._put('input',value=name)

    def constant(self,value):return self._put('constant',value=rational(value))
    def add(self,a,b):return self._put('add',(self._expr(a).index,self._expr(b).index))
    def negate(self,a):return self._put('neg',(self._expr(a).index,))
    def multiply(self,a,b):
        a,b=self._expr(a),self._expr(b)
        return self.square(a) if a.index==b.index else self._put('mul',(a.index,b.index))
    def reciprocal(self,a):return self._put('reciprocal',(self._expr(a).index,))
    def square(self,a):return self._put('square',(self._expr(a).index,))
    def sqrt(self,a):return self._put('sqrt',(self._expr(a).index,))
    def minimum(self,a,b):return self._put('minimum',(self._expr(a).index,self._expr(b).index))
    def maximum(self,a,b):return self._put('maximum',(self._expr(a).index,self._expr(b).index))
    def clip(self,value,lower,upper):
        """Exactly min(max(value,lower),upper), even for algebraic endpoints.

        The interval evaluator never guesses endpoint ordering. A caller using
        this as projection onto [lower,upper] must prove lower<=upper in its
        source specification; min/max themselves are defined without that gate.
        """
        return self.minimum(self.maximum(value,lower),upper)

    def freeze(self,outputs):
        items=outputs.items() if isinstance(outputs,Mapping) else outputs
        pairs=tuple((name,self._expr(value).index) for name,value in items)
        return _normalize_dag(ExpressionDAG(tuple(self._nodes),tuple(self._inputs),pairs))


def _normalize_dag(dag):
    if not isinstance(dag,ExpressionDAG):raise ValueError('An immutable ExpressionDAG is required')
    if any(not isinstance(v,tuple) for v in (dag.nodes,dag.input_names,dag.outputs)):
        raise ValueError('DAG collections must be immutable tuples')
    nodes=[];inputs=[]
    for i,node in enumerate(dag.nodes):
        if not isinstance(node,Node) or node.op not in _ARITY or not isinstance(node.args,tuple):
            raise ValueError('Unknown or malformed DAG node')
        if len(node.args)!=_ARITY[node.op] or any(type(j) is not int or not 0<=j<i for j in node.args):
            raise ValueError('DAG arguments must refer only to earlier nodes')
        if node.op=='constant':value=rational(node.value)
        elif node.op=='input':
            value=node.value
            if not isinstance(value,str) or not value or value in inputs:
                raise ValueError('DAG input names must be nonempty and occur exactly once')
            inputs.append(value)
        else:
            if node.value is not None:raise ValueError('Only input/constant nodes carry a literal')
            value=None
        nodes.append(Node(node.op,node.args,value))
    if tuple(inputs)!=dag.input_names:raise ValueError('Declared input order differs from actual DAG nodes')
    if not dag.outputs:raise ValueError('At least one named output is required')
    names=[]
    for pair in dag.outputs:
        if not isinstance(pair,tuple) or len(pair)!=2:raise ValueError('Immutable named output pairs required')
        name,index=pair
        if not isinstance(name,str) or not name or name in names or type(index) is not int or not 0<=index<len(nodes):
            raise ValueError('Distinct output names and valid node indices required')
        names.append(name)
    return ExpressionDAG(tuple(nodes),tuple(inputs),dag.outputs)


def _plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,Mapping):
        if any(not isinstance(k,str) for k in value):
            raise ValueError('Canonical certificate mappings require string keys')
        return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_plain(v) for v in value]
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _dag_data(dag):
    return dict(nodes=tuple((n.op,n.args,n.value) for n in dag.nodes),input_names=dag.input_names,outputs=dag.outputs)


def dag_fingerprint(dag):return _digest(_dag_data(_normalize_dag(dag)))


def _input_box(dag,inputs):
    if not isinstance(inputs,Mapping) or set(inputs)!=set(dag.input_names):
        raise ValueError('Actual input mapping must contain exactly the DAG input names')
    result={}
    for name in dag.input_names:
        value=inputs[name]
        if isinstance(value,(tuple,list)):
            if len(value)!=2:raise ValueError('Input intervals need two endpoints')
            lo,hi=map(rational,value)
        else:lo=hi=rational(value)
        if lo>hi:raise ValueError('Reversed input interval')
        result[name]=(lo,hi)
    return result


def _settings(bits,max_nodes,max_operations,max_rational_bits,include_trace):
    if type(bits) is not int or bits<32:raise ValueError('At least 32 integer fractional bits are required')
    if any(type(v) is not int or v<0 for v in (max_nodes,max_operations,max_rational_bits)) or max_rational_bits<1:
        raise ValueError('Nonnegative node/work caps and positive rational bit cap required')
    if type(include_trace) is not bool:raise ValueError('include_trace must be Boolean')
    return dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,
                max_rational_bits=max_rational_bits,include_trace=include_trace)


class _ResourceLimit(Exception):pass


def _check_rational(value,cap):
    if max(value.numerator.bit_length(),value.denominator.bit_length())>cap:
        raise _ResourceLimit('rational_bit_limit')


def _check_value(value,cap):
    if max(value.lo.bit_length(),value.hi.bit_length(),value.context.bits+1)>cap:
        raise _ResourceLimit('rational_bit_limit')


def _square(value):
    lo,hi=value.lower,value.upper
    low=F(0) if lo<=0<=hi else min(lo*lo,hi*hi)
    return value.context.interval(low,max(lo*lo,hi*hi))


def evaluate_dag(dag,inputs,*,bits=128,max_nodes=DEFAULT_MAX_NODES,
                 max_operations=DEFAULT_MAX_OPERATIONS,max_rational_bits=DEFAULT_MAX_RATIONAL_BITS,
                 include_trace=True):
    """Enclose a generic expression at exact points or on rational input boxes.

    Configuration/structural errors raise ValueError/TypeError. Resource and
    arithmetic-domain failures return unresolved and NO partial output/trace.
    max_operations counts accepted node evaluations, including inputs/literals.
    Bit caps bound accepted entries, not parsing memory or temporary products.
    """
    settings=_settings(bits,max_nodes,max_operations,max_rational_bits,include_trace)
    actual=_normalize_dag(dag);box=_input_box(actual,inputs)
    base=dict(schema=SCHEMA,dag_fingerprint=_digest(_dag_data(actual)),input_fingerprint=_digest(box),
              actual_input_intervals=box,settings=settings,node_count=len(actual.nodes),
              output_names=tuple(name for name,index in actual.outputs),
              point_inputs=all(lo==hi for lo,hi in box.values()),
              physical_existence_proved=False,arithmetic='exact-integer outward dyadic intervals')
    values=[];counts={}
    try:
        if len(actual.nodes)>max_nodes:raise _ResourceLimit('node_limit')
        if bits+1>max_rational_bits:raise _ResourceLimit('rational_bit_limit')
        for pair in box.values():
            for v in pair:_check_rational(v,max_rational_bits)
        for node in actual.nodes:
            if node.op=='constant':_check_rational(node.value,max_rational_bits)
        ctx=DyadicContext(bits)
        for node in actual.nodes:
            if len(values)>=max_operations:raise _ResourceLimit('operation_limit')
            args=tuple(values[j] for j in node.args)
            if node.op=='constant':candidate=ctx.interval(node.value)
            elif node.op=='input':candidate=ctx.interval(*box[node.value])
            elif node.op=='add':candidate=args[0]+args[1]
            elif node.op=='neg':candidate=-args[0]
            elif node.op=='mul':candidate=args[0]*args[1]
            elif node.op=='reciprocal':candidate=args[0].reciprocal()
            elif node.op=='square':candidate=_square(args[0])
            elif node.op=='sqrt':candidate=args[0].sqrt()
            elif node.op=='minimum':candidate=ctx.interval(min(v.lower for v in args),min(v.upper for v in args))
            elif node.op=='maximum':candidate=ctx.interval(max(v.lower for v in args),max(v.upper for v in args))
            else:raise AssertionError('Validated node kind not implemented')
            _check_value(candidate,max_rational_bits)
            values.append(candidate);counts[node.op]=counts.get(node.op,0)+1
        outputs={name:(values[index].lower,values[index].upper) for name,index in actual.outputs}
        result=dict(base,status='ready',reason=None,completed_nodes=len(values),operation_counts=counts,
            output_intervals=outputs,
            output_midpoints={name:(lo+hi)/2 for name,(lo,hi) in outputs.items()},
            output_radii={name:(hi-lo)/2 for name,(lo,hi) in outputs.items()},
            node_intervals=tuple((v.lower,v.upper) for v in values) if include_trace else None)
    except (_ResourceLimit,ZeroDivisionError,ValueError) as error:
        reason=str(error) if isinstance(error,_ResourceLimit) else (
            'denominator_interval_contains_zero' if isinstance(error,ZeroDivisionError) else 'sqrt_interval_not_nonnegative')
        result=dict(base,status='unresolved',reason=reason,completed_nodes=len(values),operation_counts=counts,
                    output_intervals=None,output_midpoints=None,output_radii=None,node_intervals=None)
    result['evaluation_fingerprint']=_digest(result)
    return result


def verify_evaluation(dag,inputs,certificate,*,bits=None):
    """Rebuild against actual DAG/inputs; optionally require caller's precision.

    Every claimed field, including scope, failure status, counters, precision,
    outputs and trace, is compared with a fresh deterministic evaluation.
    JSON serialization with default=str preserves rational replay.
    """
    try:
        settings=certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=evaluate_dag(dag,inputs,**settings)
        return _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
