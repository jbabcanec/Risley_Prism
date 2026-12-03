"""First-face upper kernel with independently proved positive gain lowers.

The frozen v2 enclosure/support formula is reused unchanged with a local stage
adapter. No module globals in the old proof are mutated. The only new interval
intersection is A_i >= (59/100,41/100,17/25), proved for every physical scalar
state on the original native prior in the same output strip.
"""
from fractions import Fraction as F
from pathlib import Path
from types import FunctionType,SimpleNamespace
import hashlib
import first_face_output_upper_v2 as previous
import pointwise_gain_lowers as gain_proof

HERE=previous.HERE;ROOT=previous.ROOT;rays=previous.rays
DyadicContext=previous.DyadicContext;square=previous.square;intersect=previous.intersect;plain=previous.plain
FLOORS=(F(3,10),F(1,6),F(2,5))
LOWERS=(F(59,100),F(41,100),F(17,25))


def foundations(record,bits=128):
    base=previous.foundations(record,bits)
    proof=gain_proof.derive(record,bits=bits)
    if (tuple(proof['normal_root_closed_lowers'])!=FLOORS or tuple(proof['lower_gain_bounds'])!=LOWERS
        or proof['output_strip_abs_upper']!=base['output_radius']
        or proof['original_prior']!=base['original_prior']):raise ValueError('Gain-lower foundation scope mismatch')
    base['source_hashes'].update(proof['source_hashes'])
    base['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    base['positive_gain_lower_proof']=proof
    base['positive_gain_lowers']=LOWERS
    return base


def stage(x,u,n,normal_floor,gain,vertical_floor):
    if normal_floor not in FLOORS:raise ValueError('Unproved v3 normal-root floor')
    value=rays.stage(x,u,n,normal_floor,gain,vertical_floor)
    lower=LOWERS[FLOORS.index(normal_floor)]
    value['A']=intersect(value['A'],x.context.interval(lower,gain))
    return value


_environment=dict(previous.enclosure.__globals__)
_environment['rays']=SimpleNamespace(stage=stage,base=rays.base)
_enclosure=FunctionType(previous.enclosure.__code__,_environment,'gain_lower_enclosure',previous.enclosure.__defaults__)


def enclosure(cell,radius,bits=96,cap=F(1024),proposal_lambdas=()):
    return _enclosure(cell,radius,bits,cap,proposal_lambdas=proposal_lambdas)
