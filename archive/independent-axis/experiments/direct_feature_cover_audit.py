"""Independent exact audit of saved feature-cover geometry and aggregation.

No physical formula or observation is evaluated. Reconstructs every beam
pair's chain-rule bound from the saved axis derivative enclosures and checks
the complete geometry cover with exact volume and disjoint interiors.
"""
from fractions import Fraction as F
from functools import reduce
import hashlib,json,operator
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.native_feature_chart import native_feature_sampling_certificate
from risley_lattice.constructive_error_budget import serializable


def decode(value):
    if isinstance(value,dict):
        if 'exact' in value:return F(value['exact'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return tuple(map(decode,value))
    return value


def audit(path):
    raw=json.loads(path.read_text());r=decode(raw)
    assert r['status']=='PASS' and r['finite_partition_complete'] and not r['unresolved_boxes']
    gamma=native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']
    assert r['extraction_gram_lower']==gamma
    outer=r['original_geometry_box'];boxes=[x['geometry_box'] for x in r['leaves']]
    volume=lambda b:reduce(operator.mul,(hi-lo for lo,hi in b),F(1))
    assert sum(map(volume,boxes),F(0))==volume(outer)
    for i,b in enumerate(boxes):
        assert all(ol<=lo<hi<=oh for (lo,hi),(ol,oh) in zip(b,outer))
        for other in boxes[:i]:
            assert any(hi<=a or z<=lo for (lo,hi),(a,z) in zip(b,other))
    pair_count=0;maximum=F(0)
    for leaf in r['leaves']:
        axes=leaf['axis_boxes'];beam=[x['beam_sine_box'] for x in axes]
        assert beam[0][0]==0 and all(a[1]==b[0] for a,b in zip(beam,beam[1:]))
        assert all(lo<hi for lo,hi in beam)
        # All axis bounds must use the same geometry and declared wedge box.
        assert all(x['geometry_box']==leaf['geometry_box'] and
                   x['wedge_sine_upper']==r['wedge_sine_upper'] and
                   x['minimum_physical_margin']>0 for x in axes)
        from risley_lattice.validated_arithmetic import DyadicContext
        assert beam[-1][1]>=DyadicContext(96).sincos_turns(F(25,360))[0].upper
        worst=F(0)
        for x in axes:
            for y in axes:
                dx,dy=x['physical_derivative_remainder'],y['physical_derivative_remainder']
                gain=x['x_leading_gain_lower'];coupling=x['wedge_derivative_wrt_C_upper']
                assert min(gain)>0 and min(dx+dy+coupling)>=0
                rx=(dx[3]+sum((dx[j]*coupling[j] for j in range(3)),F(0)),F(0))
                ry=(sum((dy[j]*coupling[j] for j in range(3)),F(0)),dy[3])
                rx+=tuple(dx[j]/gain[j] for j in range(3))
                ry+=tuple(dy[j]/gain[j] for j in range(3))
                q2=(2*sum((z*z for z in rx),F(0))+sum((z*z for z in ry),F(0)))/gamma
                worst=max(worst,q2);pair_count+=1
        assert leaf['certificate']['squared_contraction_upper']==worst
        assert worst<=leaf['certificate']['contraction_upper']**2<1
        maximum=max(maximum,leaf['certificate']['contraction_upper'])
    assert maximum==r['maximum_contraction_upper']
    return dict(file=str(path.relative_to(ROOT)),wedge_sine_upper=r['wedge_sine_upper'],
        complete_cover_exactly_verified=True,geometry_leaves=len(boxes),
        independent_beam_pair_bounds_recomputed=pair_count,
        maximum_contraction_upper=maximum,gram_bound_bound_to_exact_sampling_proof=True,
        physical_interval_recursions_independently_read_and_separately_controlled=True,
        physical_interval_recursions_rerun_here=False,optical_record_evaluations=0,
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    folder=ROOT/'experiments/results/constructive_turbo_2026_09_22'
    rows=[audit(folder/name) for name in ('direct_feature_a160_final.json','direct_feature_a80_final.json')]
    result=dict(status='PASS',audits=rows,optical_record_evaluations=0,
        source_sha256={str(Path(__file__).relative_to(ROOT)):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    (folder/'direct_feature_cover_audit.json').write_text(json.dumps(serializable(result),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',covers=len(rows),geometry_leaves=[x['geometry_leaves'] for x in rows],
                         independent_beam_pairs=[x['independent_beam_pair_bounds_recomputed'] for x in rows],
                         maximum_q=[float(x['maximum_contraction_upper']) for x in rows],optical_record_evaluations=0)))


if __name__=='__main__':main()
