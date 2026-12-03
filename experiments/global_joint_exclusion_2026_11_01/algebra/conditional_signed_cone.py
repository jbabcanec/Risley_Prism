"""Cell-specific signed-cone output floors and exact temporal triggers.

If the reflected beam is nonnegative and every reflected projected face
is nonnegative, u_out-u_in=s*(D-E)>=0. All air slopes are at least the
beam slope, each glass slope has the native-index lower bound used here,
and 0<=A<=1. Therefore A*Q>=min(Q_lower,0), independently of the sign
of the source position. Propagate this inequality through all three
stages, preserving the nonnegative gap and terminal-distance terms.

An observation strictly below this conditional floor implies that at least
one reflected face is strictly negative. This supplies phase-sign clauses;
it does not by itself exclude the entire native cell.
"""
from bisect import bisect_left
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,json
from native_direction_caps import HERE,ROOT,plain,digest
from risley_lattice.exact_prior import export_prior,NATIVE_NAMES
from risley_lattice.validated_arithmetic import DyadicContext


def q(v):
    if isinstance(v,bool):raise ValueError('Boolean is not a coordinate')
    return F(v)


def source_hashes():
    paths=(Path(__file__),ROOT/'risley_lattice/exact_prior.py',ROOT/'risley_lattice/fmodel.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',
        ROOT/'paper/REGULAR_SIGNED_CONE_2026_09_17.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@lru_cache(maxsize=16384)
def beam_bounds(beta,bits):
    if not 0<=beta<=25:raise ValueError('Nonnegative native beam lower required')
    sn,cs=DyadicContext(bits).sincos_turns(beta/360)
    return max(F(0),sn.lower),max(F(0),(sn/cs).lower)


@lru_cache(maxsize=32768)
def glass_lower(horizontal,index_upper,bits):
    I=DyadicContext(bits).interval
    return max(F(0),(I(horizontal)/I(index_upper*index_upper-horizontal*horizontal).sqrt()).lower)


class Oracle:
    def __init__(self,record,*,bits=96):
        if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 dyadic bits required')
        self.bits=bits
        self.prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
        if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong model/clock')
        if tuple(record['native_parameter_names'])!=tuple(NATIVE_NAMES):raise ValueError('Wrong native order')
        lo,hi=tuple(map(q,record['prior_lower'])),tuple(map(q,record['prior_upper']))
        if len(lo)!=18 or len(hi)!=18 or tuple(zip(lo,hi))!=self.prior:raise ValueError('Original prior changed')
        self.eta=q(record['eta']);self.count=record['n_samples']
        if self.eta<0 or type(self.count) is not int or self.count<1 or len(record['positions'])!=self.count:raise ValueError('Invalid record')
        self.positions=tuple(tuple(map(q,row)) for row in record['positions'])
        if any(len(row)!=2 for row in self.positions):raise ValueError('Two axes per sample required')
        self.sources=source_hashes();self.record_binding=digest(record)
        self.binding=digest(dict(record=self.record_binding,prior=self.prior,bits=bits,sources=self.sources))
        self.sorted_values={}
        for axis in range(2):
            for sign in (-1,1):
                rows=sorted((sign*row[axis]+self.eta,k) for k,row in enumerate(self.positions))
                self.sorted_values[axis,sign]=(tuple(v for v,k in rows),tuple(k for v,k in rows))

    def cell(self,cell):
        b=tuple(tuple(map(q,p)) for p in cell)
        if len(b)!=18 or any(len(p)!=2 for p in b) or any(not a<=lo<=hi<=c for (lo,hi),(a,c) in zip(b,self.prior)):
            raise ValueError('Cell outside original native18 prior')
        return b

    def floor(self,cell,axis,sign):
        b=self.cell(cell)
        if type(axis) is not int or axis not in (0,1) or type(sign) is not int or sign not in (-1,1):raise ValueError('Axis/sign required')
        beta=b[14+axis][0] if sign==1 else -b[14+axis][1]
        if beta<0:return None
        source=b[16+axis][0] if sign==1 else -b[16+axis][1]
        horizontal,slope=beam_bounds(beta,self.bits)
        position=source+6*slope;stages=[]
        for j in range(3):
            glass=glass_lower(horizontal,b[9+j][1],self.bits)
            argument=position+3*glass;distance=b[12 if j==2 else 13][0]
            position=min(argument,F(0))+distance*slope
            stages.append(dict(prism=j,glass_slope_lower=glass,source_argument_lower=argument,
                distance_lower=distance,position_lower=position))
        baseline=min(source,F(0))+b[12][0]*slope
        if position<baseline:raise ArithmeticError('Strengthened cone floor failed baseline dominance')
        return dict(axis=axis,sign=sign,reflected_beam_lower=beta,reflected_source_lower=source,
            beam_horizontal_lower=horizontal,beam_air_slope_lower=slope,
            stages=tuple(stages),conditional_output_lower=position,baseline_output_lower=baseline)

    def build(self,cell):
        b=self.cell(cell);envelopes=[];triggers=[]
        wedge_signs=[]
        for lo,hi in b[3:6]:
            wedge_signs.append(1 if lo>=0 else -1 if hi<=0 else None)
        for axis in range(2):
            for sign in (-1,1):
                bound=self.floor(b,axis,sign)
                if bound is None:continue
                envelopes.append(bound);values,indices=self.sorted_values[axis,sign]
                stop=bisect_left(values,bound['conditional_output_lower'])
                for value,k in zip(values[:stop],indices[:stop]):
                    triggers.append(dict(sample=k,axis=axis,sign=sign,reflected_observed_upper=value,
                        conditional_output_lower=bound['conditional_output_lower'],
                        exact_contradiction_gap=bound['conditional_output_lower']-value))
        return dict(format='conditional_native_signed_cone_triggers_v1',binding=self.binding,
            record_binding=self.record_binding,source_hashes=self.sources,bits=self.bits,
            cell=b,cell_binding=digest(b),wedge_signs=tuple(wedge_signs),envelopes=tuple(envelopes),
            triggers=tuple(triggers),trigger_count=len(triggers),
            necessary_relation='for each trigger, at least one sign*s_i(sample)<0',
            fixed_wedge_sign_phase_relation='at least one sign*wedge_sign_i*rotor_i(sample)<0',
            zero_wedge_rotor_alternative_is_only_a_safe_relaxation=True,
            mixed_wedge_cells_require_sign_partition_or_a_more_general_mapper=True,
            all_native_coordinates_free_inside_declared_cell=True,
            cell_excluded=False,global_recovery_proved=False)

    def verify(self,cell,certificate):
        try:return digest(self.build(cell))==digest(certificate)
        except (ValueError,TypeError,KeyError,ArithmeticError):return False

