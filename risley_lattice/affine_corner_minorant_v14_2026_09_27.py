"""Exact four-affine corner reduction and common-slope minorants.

Corner programs retain the whole original DAG. Coefficient extraction is
structural and conservative: nonlinear dependence on an affine input is
refused. Numerical enclosures reuse the frozen v13 partial Taylor kernel.
"""
from fractions import Fraction as F
from itertools import product

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial

SCHEMA='risley.affine_corner_minorant.v14'


def _plain(value):
    if isinstance(value,arithmetic.ExpressionDAG):
        return {'expression_dag_sha256':arithmetic.dag_fingerprint(value)}
    if isinstance(value,dict):
        if any(type(key) is not str for key in value):raise ValueError('String mapping keys required')
        return {key:_plain(item) for key,item in value.items()}
    if isinstance(value,tuple):return tuple(_plain(item) for item in value)
    if isinstance(value,list):return [_plain(item) for item in value]
    return value


def _digest(value):return arithmetic._digest(_plain(value))


class _Builder(arithmetic.ExpressionBuilder):
    def __init__(self,source,max_nodes):
        super().__init__();self.max_nodes=max_nodes
        if len(source.nodes)>max_nodes:raise ArithmeticError('node_cap')
        self._nodes=list(source.nodes)
        self._intern={node:j for j,node in enumerate(source.nodes)}
        self._inputs=list(source.input_names)

    def _put(self,op,args=(),value=None):
        result=super()._put(op,args,value)
        if len(self._nodes)>self.max_nodes:raise ArithmeticError('node_cap')
        return result


def _names(value,actual,count):
    names=tuple(value)
    if len(names)!=count or len(set(names))!=count or any(type(n) is not str or n not in actual for n in names):
        raise ValueError('Distinct actual named coordinates required')
    return names


def _affine_context(dag,affine_names,affine_box,retained_affine_names):
    names=_names(affine_names,dag.input_names,4)
    retained=_names(retained_affine_names,names,2)
    if not isinstance(affine_box,dict) or set(affine_box)!=set(names) or any(type(n) is not str for n in affine_box):
        raise ValueError('Exactly the four affine intervals required')
    return names,{name:partial._pair(affine_box[name]) for name in names},retained


def _extract(builder,source,output_index,names):
    """Return beta,C1..C4, all structurally independent of affine inputs."""
    zero=builder.constant(0);one=builder.constant(1)
    def iszero(value):
        n=builder._nodes[value.index]
        return n.op=='constant' and n.value==0
    def add(a,b):return b if iszero(a) else a if iszero(b) else a+b
    def mul(a,b):return zero if iszero(a) or iszero(b) else a*b
    active=set();todo=[output_index]
    while todo:
        j=todo.pop()
        if j not in active:active.add(j);todo.extend(source.nodes[j].args)
    values={};dependent={};tainted={}
    for j in sorted(active):
        node=source.nodes[j];value=arithmetic.Expr(builder,j)
        tainted[j]=(node.op=='input' and node.value in names) or any(tainted[k] for k in node.args)
        if node.op=='input' and node.value in names:
            parts=(zero,)+tuple(one if name==node.value else zero for name in names)
        elif not tainted[j]:
            parts=(value,)+(zero,)*4
        elif node.op=='add':parts=tuple(add(a,b) for a,b in zip(values[node.args[0]],values[node.args[1]]))
        elif node.op=='neg':parts=tuple(zero if iszero(a) else -a for a in values[node.args[0]])
        elif node.op=='mul':
            left,right=node.args
            if dependent[left] and dependent[right]:raise ValueError('Nonlinear product of affine coordinates')
            dep,ind=(left,right) if dependent[left] else (right,left)
            parts=tuple(mul(a,values[ind][0]) for a in values[dep])
        elif not any(dependent[k] for k in node.args):
            # Remove canceled affine dependencies from selected corner jets,
            # while the original source nodes remain in the guarded prefix.
            parts=(builder._put(node.op,tuple(values[k][0].index for k in node.args),node.value),)+(zero,)*4
        else:raise ValueError('Nonlinear operation depends on an affine coordinate: '+node.op)
        values[j]=parts;dependent[j]=any(not iszero(a) for a in parts[1:])
    return values[output_index]


def _substitution_plan(source,output_index,names):
    active=set();todo=[output_index]
    while todo:
        j=todo.pop()
        if j not in active:active.add(j);todo.extend(source.nodes[j].args)
    active=tuple(sorted(active));depends={}
    for j in active:
        node=source.nodes[j]
        depends[j]=(node.op=='input' and node.value in names) or any(depends[k] for k in node.args)
    return active,depends


def _substitute_corner(builder,source,output_index,names,corner,plan):
    """Preserve original grouping, changing only the four affine leaves.

    Exact literal arithmetic may fold newly constant expressions. The entire
    original DAG prefix still enforces domains of all original operations.
    """
    active,depends=plan;values={};endpoints=dict(zip(names,corner))
    for j in active:
        node=source.nodes[j]
        if not depends[j]:value=arithmetic.Expr(builder,j)
        elif node.op=='input':value=builder.constant(endpoints[node.value])
        else:
            args=tuple(values[k] for k in node.args)
            literals=tuple(builder._nodes[arg.index] for arg in args)
            if all(arg.op=='constant' for arg in literals) and node.op in ('add','neg','mul','square'):
                numbers=tuple(arg.value for arg in literals)
                if node.op=='add':number=numbers[0]+numbers[1]
                elif node.op=='neg':number=-numbers[0]
                elif node.op=='mul':number=numbers[0]*numbers[1]
                else:number=numbers[0]*numbers[0]
                value=builder.constant(number)
            else:value=builder._put(node.op,tuple(arg.index for arg in args),node.value)
        values[j]=value
    return values[output_index]


def compile_affine_corner_program(dag,*,output_name,affine_names,affine_box,
                                 retained_affine_names,max_nodes=450000):
    """Append sixteen RAW corner expressions; no slope or data values supplied."""
    out=dict(schema=SCHEMA+'.program',status='unresolved',reason=None,dag=None,
        source_binding_verified=False,physical_existence_proved=False)
    try:
        source=arithmetic._normalize_dag(dag)
        if type(max_nodes) is not int or max_nodes<0:raise ValueError('Nonnegative node cap required')
        names,box,retained=_affine_context(source,affine_names,affine_box,retained_affine_names)
        if type(output_name) is not str or output_name not in dict(source.outputs):raise ValueError('Actual scalar output required')
        builder=_Builder(source,max_nodes)
        output_index=dict(source.outputs)[output_name]
        parts=_extract(builder,source,output_index,names)
        plan=_substitution_plan(source,output_index,names)
        outputs={name:arithmetic.Expr(builder,j) for name,j in source.outputs}
        reserved=tuple('affine_corner:'+str(j) for j in range(16))
        if any(name in outputs for name in reserved):raise ValueError('Reserved corner output name collision')
        corners=[]
        for index,sides in enumerate(product((0,1),repeat=4)):
            corner=tuple(box[name][side] for name,side in zip(names,sides))
            value=_substitute_corner(builder,source,output_index,names,corner,plan)
            outputs[reserved[index]]=value
            corners.append(dict(index=index,sides=sides,affine_corner=corner,
                source_corner=tuple(corner[names.index(name)] for name in retained),
                output_name=reserved[index],output_node=value.index))
        program=builder.freeze(outputs)
        d=dict(original_dag_fingerprint=arithmetic.dag_fingerprint(source),
            original_node_count=len(source.nodes),original_output_name=output_name,
            affine_names=names,affine_box=box,retained_affine_names=retained,
            affine_coefficient_nodes=tuple(part.index for part in parts),
            corner_bindings=tuple(corners),all16_corners_retained=True,
            original_prefix_retained=True,raw_corner_outputs_independent_of_slopes=True,
            corner_construction='direct_original_ancestor_substitution',
            original_corner_factorization_preserved=True,
            affine_independent_original_nodes_reused=True,
            affine_extraction_verified=True,original_domains_retained=True,
            dag_fingerprint=arithmetic.dag_fingerprint(program))
        out.update(status='ready',dag=program,node_count=len(program.nodes),declaration=d,
                   settings=dict(max_nodes=max_nodes),fingerprint=_digest(d))
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
        out['reason']=str(error)
    return out


def verify_affine_corner_program(dag,program,*,output_name,affine_names,affine_box,retained_affine_names):
    try:
        actual=compile_affine_corner_program(dag,output_name=output_name,affine_names=affine_names,
            affine_box=affine_box,retained_affine_names=retained_affine_names,**program['settings'])
        return actual['status']=='ready' and actual==program and _digest(actual)==_digest(program)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def combine_corner_enclosures(*,affine_names,affine_box,retained_affine_names,
        inner_names,inner_box,anchor,records,wedge_slopes,source_slopes):
    """Pure exact algebra; supplied V/G/Q provenance is explicitly conditional.

    This function never runs jets, so common slopes can change freely. Every
    corner includes raw f, before subtracting the fixed source-slope term.
    """
    names=tuple(affine_names);retained=tuple(retained_affine_names);inner=tuple(inner_names)
    if len(names)!=4 or len(set(names))!=4 or any(type(n) is not str for n in names):raise ValueError('Four affine names required')
    if len(retained)!=2 or len(set(retained))!=2 or any(n not in names for n in retained):raise ValueError('Two retained affine names required')
    if len(inner)!=3 or len(set(inner))!=3 or any(type(n) is not str or n in names for n in inner):raise ValueError('Three distinct nonaffine inner coordinates required')
    def mapping(value,keys,pair=False):
        if not isinstance(value,dict) or set(value)!=set(keys) or any(type(n) is not str for n in value):raise ValueError('Exact coordinate mapping required')
        return {n:(partial._pair(value[n]) if pair else partial._q(value[n])) for n in keys}
    Z=mapping(affine_box,names,True);X=mapping(inner_box,inner,True);point=mapping(anchor,inner)
    a=mapping(wedge_slopes,inner);s=mapping(source_slopes,retained)
    if any(not X[n][0]<=point[n]<=X[n][1] for n in inner):raise ValueError('Inner anchor outside original box')
    records=tuple(records)
    if len(records)!=16:raise ValueError('Every one of the sixteen closed corners is required')
    displacement={n:(X[n][0]-point[n],X[n][1]-point[n]) for n in inner}
    constants=[];normalized=[]
    for index,(sides,record) in enumerate(zip(product((0,1),repeat=4),records)):
        corner=tuple(Z[n][side] for n,side in zip(names,sides))
        pcorner=tuple(corner[names.index(n)] for n in retained)
        if type(record.get('index')) is not int or record['index']!=index:raise ValueError('Canonical indexed corner order required')
        if tuple(record['corner_bits'])!=sides or any(type(bit) is not int for bit in record['corner_bits']):
            raise ValueError('Exact canonical corner bits required')
        if tuple(map(partial._q,record['affine_corner']))!=corner or tuple(map(partial._q,record['source_corner']))!=pcorner:
            raise ValueError('Corner does not match the actual four-affine box')
        V=partial._pair(record['base_value_interval']);G=mapping(record['base_gradient_intervals'],inner,True)
        Q=partial._pair(record['half_second_remainder_interval'])
        errors={n:partial._product((G[n][0]-a[n],G[n][1]-a[n]),displacement[n]) for n in inner}
        constant=V[0]+Q[0]+sum(v[0] for v in errors.values())-sum(a[n]*point[n] for n in inner)-sum(s[n]*p for n,p in zip(retained,pcorner))
        constants.append(constant)
        normalized.append(dict(index=index,corner_bits=sides,affine_corner=corner,source_corner=pcorner,
            base_value_interval=V,base_gradient_intervals=G,half_second_remainder_interval=Q,
            slope_error_intervals=errors,minorant_constant=constant))
    lower=min(constants)
    return dict(schema=SCHEMA+'.combination',status='conditional_minorant',
        affine_names=names,affine_box=Z,retained_affine_names=retained,
        inner_names=inner,inner_box=X,anchor=point,wedge_slopes=a,source_slopes=s,
        records=tuple(normalized),constant=lower,corner_constants=tuple(constants),
        all16_corners_checked=True,enclosure_provenance_verified=False,
        source_binding_verified=False,physical_existence_proved=False)


def certify_affine_corner_minorant(dag,inputs,*,output_name,affine_names,
        retained_affine_names,inner_names,anchor,wedge_slopes,source_slopes,
        bits=128,max_nodes=450000,max_operations=1800000,max_rational_bits=16384,
        max_jet_entries=3500000):
    """Reuse sixteen v13 proofs, with only the three wedge derivatives active."""
    source=arithmetic._normalize_dag(dag);box=partial._box(source,inputs)
    names=_names(affine_names,source.input_names,4)
    inner=_names(inner_names,source.input_names,3)
    if set(inner)&set(names):raise ValueError('Wedge and affine inputs must be disjoint')
    affine_box={name:box[name] for name in names}
    program=compile_affine_corner_program(source,output_name=output_name,affine_names=names,
        affine_box=affine_box,retained_affine_names=retained_affine_names,max_nodes=max_nodes)
    settings=dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,
        max_rational_bits=max_rational_bits,max_jet_entries=max_jet_entries)
    out=dict(schema=SCHEMA+'.certificate',status='unresolved',reason=None,program=program,
        inputs=box,inner_names=inner,anchor=anchor,settings=settings,corner_proofs=(),
        records=None,combination=None,enclosure_provenance_verified=False,
        source_binding_verified=False,physical_existence_proved=False)
    if program['status']!='ready':out['reason']=program['reason'];return out
    proofs=[];records=[]
    for binding in program['declaration']['corner_bindings']:
        proof=partial.certify_partial_minorant(program['dag'],box,output_name=binding['output_name'],
            inner_names=inner,anchor=anchor,coefficients=dict.fromkeys(inner,F(0)),**settings)
        proofs.append(proof)
        if proof['status']!='ready':
            out.update(reason='corner:'+str(binding['index'])+':'+str(proof['reason']),corner_proofs=tuple(proofs))
            return out
        m=proof['minorant']
        records.append(dict(index=binding['index'],corner_bits=binding['sides'],affine_corner=binding['affine_corner'],
            source_corner=binding['source_corner'],base_value_interval=m['base_value_interval'],
            base_gradient_intervals=m['base_gradient_intervals'],
            half_second_remainder_interval=m['half_second_remainder_interval']))
    combination=combine_corner_enclosures(affine_names=names,affine_box=affine_box,
        retained_affine_names=retained_affine_names,inner_names=inner,
        inner_box={name:box[name] for name in inner},anchor=anchor,records=records,
        wedge_slopes=wedge_slopes,source_slopes=source_slopes)
    out.update(status='ready',anchor=proofs[0]['anchor'],corner_proofs=tuple(proofs),
        records=tuple(records),combination=combination,enclosure_provenance_verified=True)
    return out


def verify_affine_corner_minorant(dag,inputs,certificate,*,output_name,affine_names,
        retained_affine_names,inner_names,anchor,wedge_slopes,source_slopes,bits=None):
    try:
        settings=certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=certify_affine_corner_minorant(dag,inputs,output_name=output_name,
            affine_names=affine_names,retained_affine_names=retained_affine_names,
            inner_names=inner_names,anchor=anchor,wedge_slopes=wedge_slopes,
            source_slopes=source_slopes,**settings)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
