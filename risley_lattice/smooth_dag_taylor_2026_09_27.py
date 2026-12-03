"""Exact selected smooth jets and Taylor enclosures on a whole generic DAG.

Reuse: frozen full-DAG value/domain replay, exact ArithmeticDual gradients,
and degree-two _FormalSeries algebra over the existing integer Dyadic type.
Only ancestors of requested outputs receive derivatives; all source nodes
must still pass value-domain evaluation. No optical interpretation is inferred.
"""
from collections.abc import Mapping
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from .affine_validated_arithmetic import ArithmeticDual
from .validated_arithmetic import Dyadic, DyadicContext, _FormalSeries
from .poly_dual import exact_rational as q

SCHEMA='risley.smooth_dag_taylor.v1'


class _Unresolved(Exception):
    pass


def _pair(value):
    if isinstance(value,(tuple,list)):
        if len(value)!=2:raise ValueError('An interval needs two endpoints')
        lo,hi=map(q,value)
    else:lo=hi=q(value)
    if lo>hi:raise ValueError('Reversed interval')
    return lo,hi


def _selection(source,output_names,coordinates):
    outputs=tuple(output_names)
    coords=source.input_names if coordinates is None else tuple(coordinates)
    declared=dict(source.outputs)
    if (not outputs or len(set(outputs))!=len(outputs) or
        any(not isinstance(name,str) or name not in declared for name in outputs)):
        raise ValueError('Distinct declared output names required')
    if len(set(coords))!=len(coords) or any(not isinstance(name,str) or name not in source.input_names for name in coords):
        raise ValueError('Distinct actual input names required for differentiation')
    active=set();todo=[declared[name] for name in outputs]
    while todo:
        j=todo.pop()
        if j not in active:
            active.add(j);todo.extend(source.nodes[j].args)
    return outputs,coords,tuple(sorted(active))


def _directions(source,directions):
    result=[]
    for supplied in directions:
        if not isinstance(supplied,Mapping) or any(not isinstance(name,str) or name not in source.input_names for name in supplied):
            raise ValueError('Directions must map actual input names to exact intervals')
        result.append({name:_pair(supplied.get(name,0)) for name in source.input_names})
    return tuple(result)


def _settings(bits,max_nodes,max_operations,max_rational_bits,max_jet_entries):
    arithmetic._settings(bits,max_nodes,max_operations,max_rational_bits,True)
    if type(max_jet_entries) is not int or max_jet_entries<0:
        raise ValueError('Nonnegative accepted jet-entry cap required')
    return dict(bits=bits,max_nodes=max_nodes,max_operations=max_operations,
                max_rational_bits=max_rational_bits,max_jet_entries=max_jet_entries)


def _interval(value):
    return value.lower,value.upper


def _series(value,first,second):
    return _FormalSeries([value,first,second])


def _series_operation(op,args,value):
    """Degree-two coefficients: c2 is half the directional second derivative.

    Square/sqrt/reciprocal specialize the frozen formal identities to retain
    the sign of a repeated derivative square. No source-domain node is removed.
    """
    if op=='add':result=args[0]+args[1]
    elif op=='neg':result=-args[0]
    elif op=='mul':result=args[0]*args[1]
    elif op=='square':
        a,b,c=args[0].coefficients
        result=_series(value,2*a*b,2*a*c+arithmetic._square(b))
    elif op=='sqrt':
        a,b,c=args[0].coefficients
        first=b/(2*value)
        result=_series(value,first,(c-arithmetic._square(first))/(2*value))
    elif op=='reciprocal':
        a,b,c=args[0].coefficients
        inverse2=arithmetic._square(value)
        result=_series(value,-b*inverse2,
                       arithmetic._square(b)*inverse2*value-c*inverse2)
    else:raise ValueError('Unsupported smooth series operation')
    # The independent full-source value pass can be tighter than a generic
    # multiplication (notably source square nodes); its inclusion was checked.
    return _series(value,*result.coefficients[1:])


def evaluate_smooth_dag(dag,inputs,*,output_names,coordinates=None,directions=(),
        bits=128,max_nodes=250000,max_operations=1000000,max_rational_bits=16384,
        max_jet_entries=2000000):
    """Enclose selected gradients and directional jets everywhere in the box.

    Direction intervals denote a family of fixed directions d. A returned
    second interval contains D²f(q)[d,d] for every q and d in their declared
    boxes. This is not a derivative of a direction that itself varies with q.
    Partial coordinate lists limit the gradient only; directions may use every
    input. Taylor callers must account for every varying input separately.
    """
    source=arithmetic._normalize_dag(dag);box=arithmetic._input_box(source,inputs)
    names,coords,active=_selection(source,output_names,coordinates)
    ds=_directions(source,directions)
    settings=_settings(bits,max_nodes,max_operations,max_rational_bits,max_jet_entries)
    result=dict(schema=SCHEMA+'.jets',dag_fingerprint=arithmetic.dag_fingerprint(source),
        inputs=box,output_names=names,coordinates=coords,directions=ds,settings=settings,
        status='unresolved',reason=None,value_certificate=None,output_jets=None,
        active_nodes=active,branch_choices=None,accepted_jet_entries=0,
        full_source_value_domain_checked=False,selected_outputs_smooth_proved=False,
        optical_source_binding_verified=False,physical_existence_proved=False)
    values=arithmetic.evaluate_dag(source,box,bits=bits,max_nodes=max_nodes,
        max_operations=max_operations,max_rational_bits=max_rational_bits)
    result['value_certificate']=values
    if values['status']!='ready':
        result['reason']='source_value:'+values['reason']
        return result
    result['full_source_value_domain_checked']=True
    ctx=DyadicContext(bits);zero=ctx.interval(0)
    coerce=lambda value: value if isinstance(value,Dyadic) else ctx.interval(value)
    index={name:j for j,name in enumerate(coords)};K=len(coords)
    duals={};series={};branches=[];entries=0
    try:
        for direction in ds:
            for pair in direction.values():
                for endpoint in pair:arithmetic._check_rational(endpoint,max_rational_bits)
        # Precomputed intervals retain every source operation's domain check,
        # even for inactive or symbolically canceled nodes.
        interval_values=values['node_intervals']
        for j in active:
            node=source.nodes[j];args=node.args
            cost=K+3*len(ds)
            if entries+cost>max_jet_entries:raise _Unresolved('jet_entry_limit')
            value=ctx.interval(*interval_values[j])
            selected=None
            if node.op in ('minimum','maximum'):
                if args[0]==args[1]:selected=args[0]
                else:
                    a,b=(interval_values[k] for k in args)
                    if a[1]<b[0]:selected=args[0] if node.op=='minimum' else args[1]
                    elif b[1]<a[0]:selected=args[1] if node.op=='minimum' else args[0]
                    else:raise _Unresolved('active_minmax_branch_not_strict:'+str(j))
                branches.append((j,selected))
            if node.op=='sqrt' and value.lower<=0:
                raise _Unresolved('active_sqrt_not_strictly_positive:'+str(j))
            if node.op=='input':
                derivative=tuple(ctx.interval(int(index.get(node.value)==k)) for k in range(K))
                dual=ArithmeticDual(value,derivative,coerce)
                jets=tuple(_series(value,ctx.interval(*d[node.value]),zero) for d in ds)
            elif node.op=='constant':
                dual=ArithmeticDual(value,(zero,)*K,coerce)
                jets=tuple(_series(value,zero,zero) for _ in ds)
            elif selected is not None:
                dual=duals[selected];jets=series[selected]
            else:
                operands=tuple(duals[k] for k in args)
                if node.op=='add':dual=operands[0]+operands[1]
                elif node.op=='neg':dual=-operands[0]
                elif node.op in ('mul','square'):
                    dual=operands[0]*(operands[0] if node.op=='square' else operands[1])
                elif node.op=='reciprocal':dual=operands[0].reciprocal()
                elif node.op=='sqrt':dual=operands[0].sqrt()
                else:raise ValueError('Unsupported smooth DAG node')
                jets=tuple(_series_operation(node.op,tuple(series[k][d] for k in args),value)
                           for d in range(len(ds)))
            dual=ArithmeticDual(value,dual.d,coerce)
            jets=tuple(_series(value,*jet.coefficients[1:]) for jet in jets)
            for interval in tuple(dual.d)+tuple(c for jet in jets for c in jet.coefficients):
                arithmetic._check_value(interval,max_rational_bits)
            duals[j]=dual;series[j]=jets;entries+=cost
        outputs={};declared=dict(source.outputs)
        for name in names:
            j=declared[name]
            directional=[]
            for s in series[j]:
                second=2*s.coefficients[2]
                arithmetic._check_value(second,max_rational_bits)
                directional.append(dict(first=_interval(s.coefficients[1]),
                    half_second=_interval(s.coefficients[2]),second=_interval(second)))
            outputs[name]=dict(value=interval_values[j],
                gradient={coordinate:_interval(v) for coordinate,v in zip(coords,duals[j].d)},
                directional=tuple(directional))
        result.update(status='ready',output_jets=outputs,branch_choices=tuple(branches),
                      selected_outputs_smooth_proved=True)
    except (arithmetic._ResourceLimit,_Unresolved,ZeroDivisionError,ValueError) as error:
        result['reason']=str(error)
    result['accepted_jet_entries']=entries
    return result


def verify_smooth_dag(dag,inputs,certificate,*,output_names,coordinates=None,
                      directions=(),bits=None):
    """Replay actual source/box/outputs/gradient directions and derivative seeds."""
    try:
        settings=certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=evaluate_smooth_dag(dag,inputs,output_names=output_names,
            coordinates=coordinates,directions=directions,**settings)
        return actual==certificate and arithmetic._digest(actual)==arithmetic._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def _point(source,box,center):
    if center is None:return {name:(lo+hi)/2 for name,(lo,hi) in box.items()}
    point=arithmetic._input_box(source,center)
    if any(lo!=hi or not box[name][0]<=lo<=box[name][1] for name,(lo,hi) in point.items()):
        raise ValueError('Taylor center must be a single exact point inside every input interval')
    return {name:lo for name,(lo,hi) in point.items()}


def enclose_taylor(dag,inputs,*,output_names,center=None,coordinates=None,corner_cuts=True,
        bits=128,max_nodes=250000,max_operations=1000000,max_rational_bits=16384,
        max_jet_entries=2000000):
    """Combine natural, center second-order and opposite-corner first-order ranges.

    The directional jet is seeded by the entire displacement box Q-center.
    Its degree-two coefficient is the Taylor remainder enclosure, with no
    extra factor or radius multiplication. Every varying input must be among
    coordinates; omitted singleton data inputs remain bound in the full DAG.
    """
    source=arithmetic._normalize_dag(dag);box=arithmetic._input_box(source,inputs)
    names,coords,_=_selection(source,output_names,coordinates)
    if any(lo<hi and name not in coords for name,(lo,hi) in box.items()):
        raise ValueError('Taylor coordinates must include every varying DAG input')
    if type(corner_cuts) is not bool:raise ValueError('corner_cuts must be Boolean')
    point=_point(source,box,center)
    settings=_settings(bits,max_nodes,max_operations,max_rational_bits,max_jet_entries)
    displacement={name:(lo-point[name],hi-point[name]) for name,(lo,hi) in box.items()}
    result=dict(schema=SCHEMA+'.taylor',dag_fingerprint=arithmetic.dag_fingerprint(source),
        inputs=box,output_names=names,coordinates=coords,center=point,corner_cuts=corner_cuts,
        settings=settings,status='unresolved',reason=None,whole_jet=None,center_jet=None,
        corner_values=None,output_enclosures=None,physical_existence_proved=False,
        optical_source_binding_verified=False,all_varying_inputs_retained=True)
    whole=evaluate_smooth_dag(source,box,output_names=names,coordinates=coords,
        directions=(displacement,),**settings)
    result['whole_jet']=whole
    if whole['status']!='ready':result['reason']='whole_jet:'+whole['reason'];return result
    middle=evaluate_smooth_dag(source,point,output_names=names,coordinates=coords,**settings)
    result['center_jet']=middle
    if middle['status']!='ready':result['reason']='center_jet:'+middle['reason'];return result
    corners=[]
    if corner_cuts:
        for side in (0,1):
            corner={name:pair[side] for name,pair in box.items()}
            certificate=arithmetic.evaluate_dag(source,corner,bits=bits,max_nodes=max_nodes,
                max_operations=max_operations,max_rational_bits=max_rational_bits)
            corners.append(dict(point=corner,certificate=certificate))
            if certificate['status']!='ready':
                result.update(reason='corner_value:'+certificate['reason'],corner_values=tuple(corners))
                return result
    result['corner_values']=tuple(corners)
    ctx=DyadicContext(bits);outputs={}
    try:
        for name in names:
            whole_output=whole['output_jets'][name];center_output=middle['output_jets'][name]
            linear=ctx.interval(*center_output['value'])
            for coordinate in coords:
                linear=linear+ctx.interval(*center_output['gradient'][coordinate])*ctx.interval(*displacement[coordinate])
            remainder=whole_output['directional'][0]['half_second']
            taylor=linear+ctx.interval(*remainder)
            ranges=[whole_output['value'],_interval(taylor)];cuts=[]
            for item in corners:
                anchor=item['point'];value=item['certificate']['output_intervals'][name]
                low_coeff={};up_coeff={};low=F(value[0]);up=F(value[1])
                for coordinate in coords:
                    lo,hi=whole_output['gradient'][coordinate]
                    at_lower=anchor[coordinate]==box[coordinate][0]
                    low_coeff[coordinate]=lo if at_lower else hi
                    up_coeff[coordinate]=hi if at_lower else lo
                    low-=low_coeff[coordinate]*anchor[coordinate]
                    up-=up_coeff[coordinate]*anchor[coordinate]
                lower=low+sum(min(a*box[c][0],a*box[c][1]) for c,a in low_coeff.items())
                upper=up+sum(max(a*box[c][0],a*box[c][1]) for c,a in up_coeff.items())
                ranges.append((lower,upper))
                cuts.append(dict(anchor=anchor,lower_constant=low,lower_coefficients=low_coeff,
                    upper_constant=up,upper_coefficients=up_coeff,range_interval=(lower,upper)))
                for v in tuple(low_coeff.values())+tuple(up_coeff.values())+(low,up,lower,upper):
                    arithmetic._check_rational(v,max_rational_bits)
            intersection=max(pair[0] for pair in ranges),min(pair[1] for pair in ranges)
            if intersection[0]>intersection[1]:raise _Unresolved('inconsistent_enclosure_intersection')
            arithmetic._check_value(taylor,max_rational_bits)
            outputs[name]=dict(natural_interval=whole_output['value'],
                center_value_interval=center_output['value'],center_gradient=center_output['gradient'],
                quadratic_remainder_interval=remainder,center_taylor_interval=_interval(taylor),
                corner_cuts=tuple(cuts),intersection_interval=intersection)
        result.update(status='ready',output_enclosures=outputs)
    except (arithmetic._ResourceLimit,_Unresolved,ValueError,ArithmeticError) as error:
        result['reason']=str(error)
    return result


def verify_taylor(dag,inputs,certificate,*,output_names,center=None,coordinates=None,
                  corner_cuts=True,bits=None):
    """Recompute all jets, anchors, cuts and intersections against caller inputs."""
    try:
        settings=certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits']!=bits):return False
        actual=enclose_taylor(dag,inputs,output_names=output_names,center=center,
            coordinates=coordinates,corner_cuts=corner_cuts,**settings)
        return actual==certificate and arithmetic._digest(actual)==arithmetic._digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
