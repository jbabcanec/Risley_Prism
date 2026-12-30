"""All-sample signed optical-cone exclusions using exact rotor sign cells.

At any retained sample, a nonpositive beam and three nonpositive effective
faces imply output<=5; the positive reflection implies output>=-5. This is
the existing source-safe signed-cone theorem, with no monotonic-position
assumption. Wedges, phases and speeds retain their native order.

For ideal t=k/20, turns=N*k/20+ay/360 is rational affine. Sine is nonnegative
on[m,m+1/2] and nonpositive on[m+1/2,m+1]; cosine shifts turns by1/4. Whole
closed interval containment in these half periods proves signs exactly.
Uncertain signs never exclude. No sampled trigonometric sign is trusted.

The grid proof keeps all32 wedge/beam sign orthants and all native phases.
For each first/second speed-bin pair it stores the excluded third-bin bitset.
The complement is explicitly retained, including unresolved grid cells.
Closed sign/grid boundaries overlap but never leave a coverage gap.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import sys

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import fourier_cell as fc
from risley_lattice.exact_prior import export_prior


def sources():
    paths=(Path(__file__),HERE/'fourier_cell.py',fc.ROOT/'risley_lattice/exact_prior.py',
        fc.ROOT/'risley_lattice/fmodel.py',fc.ROOT/'paper/REGULAR_SIGNED_CONE_2026_09_17.md',
        fc.ROOT/'paper/RAY_TRANSFER_ELIMINATION.md')
    return {str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sine_signs(lo,hi):
    """Bit1: entire interval sine>=0; bit2: entire interval sine<=0."""
    lo,hi=fc.q(lo),fc.q(hi)
    if lo>hi:raise ValueError('Reversed phase interval')
    m=lo.__floor__();n=(lo-F(1,2)).__floor__()
    return (1 if hi<=m+F(1,2) else 0)|(2 if hi<=n+1 else 0)


def factor_masks(speed,phase,count):
    speed,phase=tuple(map(fc.q,speed)),tuple(map(fc.q,phase))
    if len(speed)!=2 or len(phase)!=2 or speed[0]>speed[1] or phase[0]>phase[1]:
        raise ValueError('Ordered speed and native phase intervals required')
    out={(axis,sign):0 for axis in (0,1) for sign in (-1,1)}
    for k in range(count):
        lo=F(k,20)*speed[0]+phase[0]/360
        hi=F(k,20)*speed[1]+phase[1]/360
        for axis,shift in ((0,F(1,4)),(1,F(0))):
            flags=sine_signs(lo+shift,hi+shift)
            if flags&1:out[axis,1]|=1<<k
            if flags&2:out[axis,-1]|=1<<k
    return out


def derive(record):
    y,eta=fc.record_contract(record)
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if len(record.get('prior_lower',()))!=18 or len(record.get('prior_upper',()))!=18:
        raise ValueError('Full declared original native prior required')
    if tuple(zip(map(fc.q,record['prior_lower']),map(fc.q,record['prior_upper'])))!=prior:
        raise ValueError('Original prior changed')
    triggers=[]
    for axis in (0,1):
        for beam_sign in (-1,1):
            # A positive cone guarantees output>=-5, and a negative one<=5.
            indices=tuple(k for k,row in enumerate(y)
                if (row[axis]+eta < -5 if beam_sign==1 else row[axis]-eta >5))
            triggers.append(dict(axis=axis,beam_sign=beam_sign,samples=indices,
                                 mask_hex=hex(sum(1<<k for k in indices))))
    return dict(schema='all_sample_signed_cone_contract.v1',record_binding=fc.digest(dict(y=y,eta=eta)),
        model='independent_axis',clock='ideal_k_over_20',sample_count=len(y),eta=eta,
        prior=prior,triggers=triggers,source_hashes=sources(),
        all18_parameters_unknown=True,physical_order_retained=True,
        candidate_or_generator_read=False,global_recovery_proved=False)


class SignConeOracle:
    def __init__(self,record,certificate=None):
        self.certificate=derive(record)
        if certificate is not None and fc.digest(self.certificate)!=fc.digest(certificate):
            raise ValueError('Changed source/record sign-cone certificate')
        self.binding=fc.digest(self.certificate);self.prior=self.certificate['prior']
        self.count=self.certificate['sample_count'];self.all_samples=(1<<self.count)-1
        self.trigger={(v['axis'],v['beam_sign']):int(v['mask_hex'],16) for v in self.certificate['triggers']}
    def cell(self,cell):
        out=tuple(tuple(map(fc.q,p)) for p in cell)
        if len(out)!=18 or any(len(p)!=2 for p in out):raise ValueError('Eighteen intervals required')
        if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(out,self.prior)):
            raise ValueError('Cell leaves original native prior')
        return out
    def contract(self,cell):
        box=self.cell(cell);masks=[factor_masks(box[j],box[j+6],self.count) for j in range(3)]
        for axis in (0,1):
            for sign in (-1,1):
                if (box[14+axis][1]>0 if sign==-1 else box[14+axis][0]<0):continue
                common=self.trigger[axis,sign]
                for j in range(3):
                    lo,hi=box[3+j]
                    if lo==hi==0:continue  # zero wedge has both face signs
                    if lo>=0:required=sign
                    elif hi<=0:required=-sign
                    else:common=0;break
                    common &=masks[j][axis,required]
                if common:
                    k=(common&-common).bit_length()-1
                    turns=tuple((F(k,20)*box[j][0]+box[j+6][0]/360,
                                 F(k,20)*box[j][1]+box[j+6][1]/360) for j in range(3))
                    return dict(status='excluded',cell=box,certificate_binding=self.binding,
                        sample_index=k,axis=axis,beam_and_face_sign=sign,rotor_turn_intervals=turns,
                        reason='actual_output_contradicts_whole_cell_signed_cone')
        return dict(status='retained',cell=box,certificate_binding=self.binding,
                    reason='no_whole_cell_sign_contradiction',global_recovery_proved=False)
    def verify_exclusion(self,report,*,expected_cell):
        try:
            expected=self.cell(expected_cell)
            return (fc.digest(expected)==fc.digest(report['cell']) and report['status']=='excluded' and
                    fc.digest(self.contract(expected))==fc.digest(report))
        except (ValueError,TypeError,KeyError,ArithmeticError):return False
    def grid(self,step=F(1,10),phase_intervals=None,*,store_masks=False):
        if type(store_masks) is not bool:raise ValueError('store_masks must be boolean')
        step=fc.q(step)
        if step<=0 or (F(7)/step).denominator!=1:raise ValueError('Grid step must divide7 exactly')
        n=int(F(7)/step)
        if not 1<=n<=1024:raise ValueError('Grid count must be1..1024')
        phases=tuple((F(-18),F(18)) for _ in range(3)) if phase_intervals is None else tuple(tuple(map(fc.q,p)) for p in phase_intervals)
        if len(phases)!=3 or any(len(p)!=2 or not -18<=p[0]<=p[1]<=18 for p in phases):
            raise ValueError('Three original native phase subintervals required')
        bins=tuple((F(-7,2)+i*step,F(-7,2)+(i+1)*step) for i in range(n))
        cache={};tables=[]
        for phase in phases:
            if phase not in cache:cache[phase]=tuple(factor_masks(b,phase,self.count) for b in bins)
            tables.append(cache[phase])
        third={(axis,sign):[0]*self.count for axis in (0,1) for sign in (-1,1)}
        for i,table in enumerate(tables[2]):
            for key,mask in table.items():
                while mask:
                    bit=mask&-mask;k=bit.bit_length()-1;third[key][k]|=1<<i;mask-=bit
        union_cache={}
        def third_union(axis,required,common):
            key=(axis,required,common)
            if key not in union_cache:
                result=0;mask=common
                while mask:
                    bit=mask&-mask;result|=third[axis,required][bit.bit_length()-1];mask-=bit
                union_cache[key]=result
            return union_cache[key]
        branches=[];excluded=0
        for wedges in product((-1,1),repeat=3):
            for beams in product((-1,1),repeat=2):
                bad=[];branch_count=0;mask_hash=hashlib.sha256();mask_bytes=(n+7)//8
                for i in range(n):
                    for j in range(n):
                        result=0
                        for axis in (0,1):
                            b=beams[axis]
                            common=(self.trigger[axis,b]&tables[0][i][axis,b*wedges[0]]&
                                    tables[1][j][axis,b*wedges[1]])
                            result|=third_union(axis,b*wedges[2],common)
                        branch_count+=result.bit_count();mask_hash.update(result.to_bytes(mask_bytes,'little'))
                        if store_masks:bad.append(hex(result))
                excluded+=branch_count
                branches.append(dict(wedge_signs=wedges,beam_signs=beams,
                    excluded_cells=branch_count,third_bin_mask_sha256=mask_hash.hexdigest(),
                    excluded_third_bins_by_first_second_pair=bad if store_masks else None))
        return dict(schema='sampled_sign_cone_speed_grid.v1',certificate_binding=self.binding,
            source_certificate=deepcopy(self.certificate),speed_step=step,speed_bins=bins,phase_intervals=phases,
            third_axis_pair_index='first_bin*n+second_bin',branches=branches,
            stores_masks=store_masks,mask_hash_serialization='ceil(n/8) little-endian bytes per lexicographic first/second bin pair',
            implicit_complement='Every third-bin bit not excluded by the recomputed exact sign predicate is retained',
            sign_orthants=32,speed_bins_per_coordinate=n,total_grid_sign_cells=32*n**3,
            excluded_grid_sign_cells=excluded,retained_grid_sign_cells=32*n**3-excluded,
            excluded_fraction_of_declared_speed_phase_sign_domain=F(excluded,32*n**3),
            full_native_phase_prior=all(p==(F(-18),F(18)) for p in phases),
            all_unlisted_third_bins_retained=True,closed_sign_and_speed_boundaries_retained=True,
            all_other_native_ranges_full=True,global_recovery_proved=False)
    def verify_grid(self,proof,*,expected_phase_intervals=None):
        try:
            if proof['certificate_binding']!=self.binding:return False
            expected=tuple((F(-18),F(18)) for _ in range(3)) if expected_phase_intervals is None else tuple(tuple(map(fc.q,p)) for p in expected_phase_intervals)
            if fc.digest(proof['phase_intervals'])!=fc.digest(expected):return False
            fresh=self.grid(proof['speed_step'],proof['phase_intervals'],store_masks=proof['stores_masks'])
            return fc.digest(fresh)==fc.digest(proof)
        except (ValueError,TypeError,KeyError,ArithmeticError):return False
