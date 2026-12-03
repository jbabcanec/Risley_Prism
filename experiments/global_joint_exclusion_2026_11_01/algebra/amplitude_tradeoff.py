"""Zero-time Y amplitude forces a native beam/wedge tradeoff over full prior.

All time-zero Y projected face sines satisfy |s_i|<=sin18*sin|ax_i|.
The exact Snell increment is s_i*(D_i-E_i), where0<=D_i-E_i<3/2.
Thus each horizontal increment has magnitude<=|ax_i|/120 in native degrees.
If z=sin(beta_y)+sum|ax_i|/120<=1/7, every prefix horizontal component is
at most1/7. The exact affine propagation formula and gain<=11/8 then give
Y0<=U<53.14, contradicting the actual observed lower band54.137....

Consequently sin(beta_y)+sum|ax_i|/120>1/7. Concavity on the negative beam
branch and sin(t)<=t on the positive branch give a piecewise linear native
necessity. No fitted values, truth, or positive travel assumption enter it.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path
import hashlib,json
from native_signed_cone import HERE,ROOT,plain,digest,q,derive as cone_derive
from risley_lattice.validated_arithmetic import DyadicContext

BEAM_NEG=F(1,60);BEAM_POS=F(11,630);WEDGE=F(1,120);TARGET=F(1,7)

def source_hashes():
    paths=[Path(__file__),HERE/'native_signed_cone.py',HERE/'screen_step.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/fmodel.py',
        ROOT/'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        ROOT/'experiments/composed_optical_modulus_algebra_2026_09_27.py',
        ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md',ROOT/'paper/RAY_TRANSFER_ELIMINATION.md']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def beam_upper(beta):
    beta=q(beta);return beta*(BEAM_NEG if beta<=0 else BEAM_POS)

def inverse_beam_upper(value):
    value=q(value);return value/(BEAM_NEG if value<=0 else BEAM_POS)

def derive(record):
    base=cone_derive(record)  # Original prior, clock, exact allowance/data validation.
    ctx=DyadicContext(96);I=ctx.interval
    G=F(11,8);nhi=base['original_prior'][9][1]
    assert nhi*nhi-1<F(3,2)**2
    sin18=ctx.sincos_turns(F(1,20))[0]
    assert sin18.upper<F(31,100)
    assert F(3,2)*F(31,100)*BEAM_POS==F(341,42000)<WEDGE
    assert base['sin25_lower']/25>=BEAM_NEG
    h=1/I(48).sqrt();hg=10/I(8181).sqrt()
    source=5*G**3;air=6*G**3+15*(G**2+G)+200;glass=3*(G**3+G**2+G)
    upper=(I(source)+air*h+glass*hg).upper
    observed=q(record['positions'][0][1]);eta=q(record['eta']);gap=observed-eta-upper
    if gap<=0:raise ValueError('Record does not contradict the1/7 horizontal cap')
    # Replay the exact Bernstein gain certificate, independently of any fit.
    from screen_step import gain_controls
    gain=gain_controls()
    return dict(format='native_zero_time_amplitude_tradeoff_v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),sample_index=0,observed_y=observed,eta=eta,
        original_prior=base['original_prior'],source_hashes=source_hashes(),gain_replay=gain,
        horizontal_increment_per_wedge_degree=WEDGE,beam_negative_coefficient=BEAM_NEG,
        beam_positive_coefficient=BEAM_POS,horizontal_threshold=TARGET,
        air_slope_upper=h.upper,glass_slope_upper=hg.upper,
        source_coefficient=source,air_coefficient=air,glass_coefficient=glass,
        output_upper_if_all_prefix_horizontal_at_most_one_seventh=upper,
        actual_output_contradiction_gap=gap,
        strict_global_beam_y_lower=inverse_beam_upper(TARGET-54*WEDGE),
        all18_original_parameters_unknown=True,arbitrary_phase_signs_retained=True,
        only_zero_time_projected_sine_bound_used=True,travel_direction_assumption=False,
        candidate_read=False,truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

class AmplitudeTradeoffContractor:
    def __init__(self,record,certificate=None):
        proof=derive(record)
        if certificate is not None and digest(proof)!=digest(certificate):raise ValueError('Changed amplitude certificate')
        self.certificate=deepcopy(proof);self.binding=digest(proof);self.prior=proof['original_prior']
    def cell(self,cell):
        box=tuple(tuple(map(q,p)) for p in cell)
        if len(box)!=18 or any(len(p)!=2 for p in box):raise ValueError('18 ordered intervals required')
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(box,self.prior)):raise ValueError('Cell leaves original prior')
        return box
    def contract(self,cell):
        before=self.cell(cell);box=list(before)
        magnitudes=[max(abs(v) for v in box[i]) for i in (3,4,5)]
        maximum=beam_upper(box[15][1])+WEDGE*sum(magnitudes)
        if maximum<=TARGET:
            return dict(status='excluded',before=before,after=None,certificate_binding=self.binding,
                reason='zero_time_amplitude_upper_contradiction',maximum_native_linear_value=maximum)
        beta_lower=inverse_beam_upper(TARGET-WEDGE*sum(magnitudes))
        box[15]=(max(box[15][0],beta_lower),box[15][1])
        sum_lower=(TARGET-beam_upper(box[15][1]))/WEDGE
        requirements=[]
        for j,index in enumerate((3,4,5)):
            needed=max(F(0),sum_lower-sum(magnitudes[k] for k in range(3) if k!=j))
            requirements.append(needed)
            lo,hi=box[index]
            # Necessary strict lower bounds are safely closed outward here.
            if lo>=0:box[index]=(max(lo,needed),hi)
            elif hi<=0:box[index]=(lo,min(hi,-needed))
        after=tuple(box)
        assert all(lo<=hi for lo,hi in after)
        return dict(status='contracted' if after!=before else 'retained',before=before,after=after,
            certificate_binding=self.binding,reason='native_piecewise_linear_amplitude_necessity',
            maximum_native_linear_value=maximum,derived_beam_y_lower=beta_lower,
            necessary_wedge_absolute_lowers=tuple(requirements),
            unresolved_zero_crossing_wedges=tuple(i for i,r in zip((3,4,5),requirements) if r>0 and box[i][0]<0<box[i][1]))
    def partition_wedges(self,cell=None,*,parts=4,max_cells=4096):
        if type(parts) is not int or not 1<=parts<=32 or parts**3>max_cells:raise ValueError('Explicit bounded wedge partition required')
        root=self.cell(self.prior if cell is None else cell);edges=[]
        for i in (3,4,5):
            a,b=root[i];edges.append(tuple(a+(b-a)*F(k,parts) for k in range(parts+1)))
        rows=[]
        for bins in product(range(parts),repeat=3):
            box=list(root)
            for i,e,k in zip((3,4,5),edges,bins):box[i]=(e[k],e[k+1])
            rows.append(dict(bins=bins,contraction=self.contract(box)))
        volume=lambda box:prod((hi-lo for lo,hi in box),start=F(1))
        remaining=sum((volume(r['contraction']['after']) for r in rows if r['contraction']['after'] is not None),F(0))
        original=volume(root)
        return dict(format='amplitude_native_closed_wedge_grid_v1',certificate_binding=self.binding,
            root=root,parts=parts,edges=tuple(edges),cells=rows,original_volume=original,remaining_volume=remaining,
            excluded_fraction=None if original==0 else 1-remaining/original,
            closed_boundaries_retained=True,global_recovery_proved=False)
    def verify_partition(self,report,*,expected_cell):
        try:
            expected=self.cell(expected_cell)
            if self.cell(report['root'])!=expected or report['certificate_binding']!=self.binding:return False
            fresh=self.partition_wedges(expected,parts=report['parts'],max_cells=report['parts']**3)
            return digest(fresh)==digest(report)
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False

def exact_excluded_volume():
    # |ax_i| are each uniform in[0,18] under native geometric volume.
    # r=1/7-S/120; cutoff S=120/7<18, so its positive-part integral is one simplex.
    positive_part=TARGET**4/(24*WEDGE**3*18**3)
    mean_r=TARGET-WEDGE*F(27)
    mean_threshold=mean_r/BEAM_NEG+(1/BEAM_POS-1/BEAM_NEG)*positive_part
    fraction=(25+mean_threshold)/50
    assert -25<inverse_beam_upper(TARGET-54*WEDGE)<inverse_beam_upper(TARGET)<25
    return dict(excluded_fraction=fraction,positive_part_mean=positive_part,
        mean_native_beam_threshold=mean_threshold,
        all_other_dimensions_free=True,interpretation='Geometric original-native-prior volume, not probability')
