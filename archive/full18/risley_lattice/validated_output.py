"""Validated conversion from small exact sine coordinates to native degrees."""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext


def asin_degrees_enclosure(value, *, error=F(1,10**20), bits=256):
    """Return a rational interval and midpoint with a proved angle error.

    On [-1/8,1/8] turns, sin(2*pi*t) is increasing and its derivative exceeds
    4. The endpoints cover [-1/2,1/2] sine values. If a rounded sine interval
    straddles the target, that derivative bound encloses the inverse instead
    of guessing its sign. This uses no libm call.
    """
    value,error=F(value),F(error)
    if abs(value)>F(1,2) or error<=0:
        raise ValueError('Expected |sine|<=1/2 and a positive angle tolerance')
    context=DyadicContext(bits)
    lo,hi=F(-1,8),F(1,8)
    steps=0
    while (hi-lo)*180>error:
        middle=(lo+hi)/2
        sine,_=context.sincos_turns(middle)
        if sine.upper<value:
            lo=middle
        elif sine.lower>value:
            hi=middle
        else:
            radius=sine.width/4
            new_lo,new_hi=max(lo,middle-radius),min(hi,middle+radius)
            if new_hi-new_lo>=hi-lo:
                raise ValueError('Precision is insufficient for requested output tolerance')
            lo,hi=new_lo,new_hi
        steps+=1
    return dict(lower_degrees=360*lo,upper_degrees=360*hi,
                midpoint_degrees=180*(lo+hi),absolute_error_degrees=180*(hi-lo),
                iterations=steps,bits=bits,libm_used=False)
