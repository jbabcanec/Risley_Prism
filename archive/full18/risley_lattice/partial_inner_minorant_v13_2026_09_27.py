"""Whole-product affine minorants from partial inner Taylor expansion.

All unselected inputs remain intervals, including in the base evaluation.
This generic module knows no optical source, observation, or physical prior.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import smooth_dag_taylor_2026_09_27 as smooth

SCHEMA = 'risley.partial_inner_minorant.v13'


def _q(value):
    if type(value) is int or isinstance(value, F):
        return F(value)
    raise ValueError('Exact integer or Fraction required; floats and Boolean values refused')


def _pair(value):
    pair = tuple(map(_q, value)) if isinstance(value, (tuple, list)) else (_q(value), _q(value))
    if len(pair) != 2 or pair[0] > pair[1]:
        raise ValueError('Ordered exact interval required')
    return pair


def _box(dag, inputs):
    if not isinstance(inputs, dict) or any(type(k) is not str for k in inputs) or set(inputs) != set(dag.input_names):
        raise ValueError('Exactly all actual named DAG inputs required')
    return {name: _pair(inputs[name]) for name in dag.input_names}


def _product(a, b):
    values = tuple(x*y for x in a for y in b)
    return min(values), max(values)


def certify_partial_minorant(dag, inputs, *, output_name, inner_names, anchor,
        coefficients=None, bits=128, max_nodes=350000, max_operations=1500000,
        max_rational_bits=16384, max_jet_entries=3000000):
    """Certify f(h,x)>=constant+sum(coefficients[i]*x[i]) on ALL H x X.

    The anchor fixes only inner coordinates.  A caller-supplied coefficient
    vector is allowed; otherwise midpoints of whole-H base gradients are used.
    The directional c2 coefficient already contains the Taylor factor 1/2.
    Resource/domain failure returns no usable minorant.
    """
    source = arithmetic._normalize_dag(dag)
    box = _box(source, inputs)
    inner = tuple(inner_names)
    if (not inner or len(set(inner)) != len(inner) or
            any(type(name) is not str or name not in box for name in inner)):
        raise ValueError('Distinct actual inner input names required')
    if type(output_name) is not str or output_name not in dict(source.outputs):
        raise ValueError('Actual output name required')
    if not isinstance(anchor, dict) or set(anchor) != set(inner) or any(type(k) is not str for k in anchor):
        raise ValueError('Anchor must supply exactly the inner coordinates')
    point = {name: _q(anchor[name]) for name in inner}
    if any(not box[name][0] <= point[name] <= box[name][1] for name in inner):
        raise ValueError('Inner anchor lies outside original inner box')
    supplied = None
    if coefficients is not None:
        if not isinstance(coefficients, dict) or set(coefficients) != set(inner) or any(type(k) is not str for k in coefficients):
            raise ValueError('Coefficient mapping must match inner coordinates')
        supplied = {name: _q(coefficients[name]) for name in inner}
    settings = smooth._settings(bits,max_nodes,max_operations,max_rational_bits,max_jet_entries)
    displacement = {name: (box[name][0]-point[name], box[name][1]-point[name]) for name in inner}
    base_box = dict(box)
    base_box.update({name:(point[name],point[name]) for name in inner})
    out = dict(schema=SCHEMA,status='unresolved',reason=None,
        dag_fingerprint=arithmetic.dag_fingerprint(source),inputs=box,
        output_name=output_name,inner_names=inner,anchor=point,
        supplied_coefficients=supplied,settings=settings,base_inputs=base_box,
        displacement=displacement,base_jet=None,whole_jet=None,minorant=None,
        domain='entire_declared_outer_box_times_original_inner_box',
        all_outer_intervals_retained=True,source_binding_verified=False,
        physical_existence_proved=False,profile_exclusion_proved=False)
    whole = smooth.evaluate_smooth_dag(source,box,output_names=(output_name,),
        coordinates=inner,directions=(displacement,),**settings)
    out['whole_jet'] = whole
    if whole['status'] != 'ready':
        out['reason'] = 'whole_jet:'+str(whole['reason'])
        return out
    base = smooth.evaluate_smooth_dag(source,base_box,output_names=(output_name,),
        coordinates=inner,**settings)
    out['base_jet'] = base
    if base['status'] != 'ready':
        out['reason'] = 'base_jet:'+str(base['reason'])
        return out
    try:
        jet = base['output_jets'][output_name]
        gradient = jet['gradient']
        slopes = supplied if supplied is not None else {name:sum(gradient[name])/2 for name in inner}
        errors = {name:_product((gradient[name][0]-slopes[name],gradient[name][1]-slopes[name]),displacement[name]) for name in inner}
        error_lower = sum((pair[0] for pair in errors.values()),F(0))
        remainder = whole['output_jets'][output_name]['directional'][0]['half_second']
        constant = jet['value'][0] - sum((slopes[name]*point[name] for name in inner),F(0)) + error_lower + remainder[0]
        lower = constant + sum((min(slopes[name]*box[name][0],slopes[name]*box[name][1]) for name in inner),F(0))
        for value in tuple(slopes.values())+(error_lower,constant,lower)+tuple(v for pair in errors.values() for v in pair):
            arithmetic._check_rational(value,max_rational_bits)
        out.update(status='ready',minorant=dict(coefficients=slopes,constant=constant,
            base_value_interval=jet['value'],base_gradient_intervals=gradient,
            slope_error_intervals=errors,slope_error_lower=error_lower,
            half_second_remainder_interval=remainder,whole_box_lower=lower))
    except (ArithmeticError,ValueError,arithmetic._ResourceLimit) as error:
        out['reason'] = str(error)
    return out


def verify_partial_minorant(dag,inputs,certificate,*,output_name,inner_names,
                           anchor,coefficients=None,bits=None):
    """Replay actual DAG, entire product, inner anchor, slopes and settings."""
    try:
        settings = certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = certify_partial_minorant(dag,inputs,output_name=output_name,
            inner_names=inner_names,anchor=anchor,coefficients=coefficients,**settings)
        return actual == certificate and arithmetic._digest(actual) == arithmetic._digest(certificate)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
        return False
