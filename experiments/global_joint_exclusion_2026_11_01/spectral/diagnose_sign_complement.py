"""Exact streaming geometry of the implicit0.01 Hz sign-grid complement.

Counts whole grid cells whose closed speed boxes TOUCH specified zero or
signed-collision bands. These counts are not the exact volume inside those
bands, a physical feasible-volume estimate, or a probability. No retained
triples are materialized. Every regenerated exclusion-mask hash must match
the frozen proof before the diagnostic is accepted.
"""
from fractions import Fraction as F
from itertools import product
import hashlib,json
from pathlib import Path
import sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sampled_sign_cones as sc
import fourier_cell as fc
from check_sampled_sign_cones import encode,decode


def run_mask(lo,hi,n):
    lo=max(0,lo);hi=min(n-1,hi)
    return 0 if lo>hi else ((1<<(hi-lo+1))-1)<<lo


def geometry(n,m):
    """For bin i:[(i-350)/100,(i-349)/100], threshold=m/100."""
    if n!=700 or type(m) is not int or m<0:raise ValueError('Original0.01 grid and nonnegative integral centi-Hz threshold required')
    zero=run_mask(349-m,350+m,n)
    return dict(m=m,zero=zero,zero_flags=tuple(bool(zero&(1<<i)) for i in range(n)),
        same=tuple(run_mask(i-m-1,i+m+1,n) for i in range(n)),
        opposite=tuple(run_mask(699-i-m-1,699-i+m+1,n) for i in range(n)))


def unpack(c):
    r,z,s,o,zs,zo,so,zso,z1,z2,z3,s12,s13,s23,o12,o13,o23=c
    venn=dict(none=r-z-s-o+zs+zo+so-zso,zero_only=z-zs-zo+zso,
        same_only=s-zs-so+zso,opposite_only=o-zo-so+zso,
        zero_and_same_only=zs-zso,zero_and_opposite_only=zo-zso,
        same_and_opposite_only=so-zso,all_three=zso)
    assert min(venn.values())>=0 and sum(venn.values())==r
    return dict(retained_cells=r,near_zero_any=z,same_speed_collision_any=s,
        opposite_speed_collision_any=o,any_signed_collision=s+o-so,
        zero_or_signed_collision=r-venn['none'],outside_all_three=venn['none'],
        zero_by_ordered_axis=(z1,z2,z3),same_collision_by_ordered_pair=(s12,s13,s23),
        opposite_collision_by_ordered_pair=(o12,o13,o23),ordered_pair_labels=((0,1),(0,2),(1,2)),
        mutually_exclusive_touch_categories=venn,
        fraction_retained_touching_any=None if r==0 else F(r-venn['none'],r),
        fraction_retained_outside_all=None if r==0 else F(venn['none'],r))


def geometry_controls():
    checked=0
    for m in (5,10):
        g=geometry(700,m);d=F(m,100)
        # Include exact touching and one-bin-separated boundaries, negative
        # speeds, end bins and deterministic interior pairs.
        pairs=[(i,j) for i in (0,338,339,344,345,349,350,354,355,360,361,699)
            for j in (0,338,339,344,345,349,350,354,355,360,361,699)]
        pairs += [((137*k)%700,(271*k+11)%700) for k in range(100)]
        for i,j in pairs:
            a,b=F(i-350,100),F(i-349,100);c,e=F(j-350,100),F(j-349,100)
            assert g['zero_flags'][i]==(a<=d and b>=-d)
            assert bool(g['same'][i]&(1<<j))==(a-e<=d and b-c>=-d)
            assert bool(g['opposite'][i]&(1<<j))==(a+c<=d and b+e>=-d)
            checked+=3
    return checked


def main():
    started=time.perf_counter();controls=geometry_controls()
    record_path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=sc.SignConeOracle(record)
    proof_path=HERE/'speed_sign_grid_0p01.json';proof=decode(json.loads(proof_path.read_text()))['proof']
    assert proof['certificate_binding']==engine.binding and proof['speed_step']==F(1,100)
    assert proof['full_native_phase_prior'] and fc.digest(proof['source_certificate'])==fc.digest(engine.certificate)
    n=700;all_bins=(1<<n)-1;byte_width=(n+7)//8
    table=tuple(sc.factor_masks(b,(F(-18),F(18)),engine.count) for b in proof['speed_bins'])
    third={(axis,sign):[0]*engine.count for axis in (0,1) for sign in (-1,1)}
    for i,entry in enumerate(table):
        for key,mask in entry.items():
            while mask:
                bit=mask&-mask;third[key][bit.bit_length()-1]|=1<<i;mask-=bit
    union_cache={}
    def third_union(axis,required,common):
        key=(axis,required,common)
        if key not in union_cache:
            result=0
            while common:
                bit=common&-common;result|=third[axis,required][bit.bit_length()-1];common-=bit
            union_cache[key]=result
        return union_cache[key]
    wedge_signs=tuple(product((-1,1),repeat=3));beam_signs=tuple(product((-1,1),repeat=2))
    signs=tuple((w,b) for w in wedge_signs for b in beam_signs)
    hashes=[hashlib.sha256() for _ in signs];excluded=[0]*32
    thresholds=(geometry(n,5),geometry(n,10));counts=[[[0]*17 for _ in signs] for _ in thresholds]
    for i in range(n):
        for j in range(n):
            geom=[]
            for g in thresholds:
                zi,zj=g['zero_flags'][i],g['zero_flags'][j]
                sij=abs(i-j)<=g['m']+1;oij=abs(i+j-699)<=g['m']+1
                z=all_bins if zi or zj else g['zero']
                s=all_bins if sij else g['same'][i]|g['same'][j]
                o=all_bins if oij else g['opposite'][i]|g['opposite'][j]
                geom.append((z,s,o,z&s,z&o,s&o,z&s&o,zi,zj,sij,oij,g))
            # Compute each axis/beam/wedge combination once; the32 joint
            # orthants then only require an OR of two precomputed bitsets.
            axis_bad={}
            for wi,w in enumerate(wedge_signs):
                for axis in (0,1):
                    for b in (-1,1):
                        common=engine.trigger[axis,b]&table[i][axis,b*w[0]]&table[j][axis,b*w[1]]
                        axis_bad[wi,axis,b]=third_union(axis,b*w[2],common)
            for branch,(w,b) in enumerate(signs):
                wi=branch//4;bad=axis_bad[wi,0,b[0]]|axis_bad[wi,1,b[1]]
                hashes[branch].update(bad.to_bytes(byte_width,'little'));excluded[branch]+=bad.bit_count()
                retained=all_bins^bad;rc=retained.bit_count()
                if not rc:continue
                for t,(z,s,o,zs,zo,so,zso,zi,zj,sij,oij,g) in enumerate(geom):
                    c=counts[t][branch];c[0]+=rc
                    c[1]+=(retained&z).bit_count();c[2]+=(retained&s).bit_count();c[3]+=(retained&o).bit_count()
                    c[4]+=(retained&zs).bit_count();c[5]+=(retained&zo).bit_count();c[6]+=(retained&so).bit_count();c[7]+=(retained&zso).bit_count()
                    c[8]+=rc if zi else 0;c[9]+=rc if zj else 0;c[10]+=(retained&g['zero']).bit_count()
                    c[11]+=rc if sij else 0;c[12]+=(retained&g['same'][i]).bit_count();c[13]+=(retained&g['same'][j]).bit_count()
                    c[14]+=rc if oij else 0;c[15]+=(retained&g['opposite'][i]).bit_count();c[16]+=(retained&g['opposite'][j]).bit_count()
        if (i+1)%100==0:print(json.dumps(dict(first_speed_rows=i+1,total_rows=n,elapsed_seconds=time.perf_counter()-started)),flush=True)
    for index,row in enumerate(proof['branches']):
        assert tuple(row['wedge_signs'])==signs[index][0] and tuple(row['beam_signs'])==signs[index][1]
        assert excluded[index]==row['excluded_cells'] and hashes[index].hexdigest()==row['third_bin_mask_sha256']
    reports=[]
    def summed(rows):return [sum(row[k] for row in rows) for k in range(17)]
    for t,g in enumerate(thresholds):
        total=unpack(summed(counts[t]));assert total['retained_cells']==proof['retained_grid_sign_cells']
        reports.append(dict(threshold=F(g['m'],100),total=total,
            per_beam_sign=[dict(beam_signs=b,counts=unpack(summed([counts[t][i] for i,(_,bs) in enumerate(signs) if bs==b]))) for b in beam_signs],
            per_wedge_sign=[dict(wedge_signs=w,counts=unpack(summed([counts[t][i] for i,(ws,_) in enumerate(signs) if ws==w]))) for w in wedge_signs],
            per_joint_sign_orthant=[dict(wedge_signs=w,beam_signs=b,counts=unpack(counts[t][i])) for i,(w,b) in enumerate(signs)]))
    result=dict(format='exact_sign_complement_collision_diagnostic.v1',status='pass',
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        frozen_grid_proof_file_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_hashes=sc.sources(),certificate_binding=engine.binding,
        speed_step=F(1,100),ordered_axes_preserved=True,full_native_phases=True,
        interval_touch_definition='Closed speed cell intersects |Ni|<=delta or |Ni-Nj|<=delta or |Ni+Nj|<=delta; equality counts as touching',
        interpretation='Counts of entire retained grid cells touching families; not exact band-intersection volume, feasible volume, or probability',
        exact_geometry_control_assertions=controls,all32_frozen_mask_hashes_reproduced=True,
        total_retained_grid_sign_cells=proof['retained_grid_sign_cells'],threshold_reports=reports,
        runtime_seconds=time.perf_counter()-started,python=sys.version,
        candidate_or_generator_read=False,new_exclusions_claimed=False,global_recovery_proved=False)
    output=HERE/'sign_complement_collision_diagnostic.json';output.write_text(json.dumps(result,indent=2,default=encode)+'\n',encoding='utf-8')
    assert fc.digest(decode(json.loads(output.read_text())))==fc.digest(result)
    print(json.dumps(dict(status='pass',output=str(output),runtime_seconds=result['runtime_seconds'],
        retained=result['total_retained_grid_sign_cells'],thresholds=[dict(delta=str(r['threshold']),
        counts={k:r['total'][k] for k in ('near_zero_any','same_speed_collision_any','opposite_speed_collision_any','any_signed_collision','zero_or_signed_collision','outside_all_three')}) for r in reports]),indent=2),flush=True)


if __name__=='__main__':main()
