"""Exact affine-geometry and normalized-flat controls; no optical record."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.broad_wedge_geometry import geometry_wedge_gain_box
from risley_lattice.broad_wedge_geometry_monotone import geometry_monotone_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable


def vertex_controls():
    # Nonoptical rational affine numerators: exact convex vertex weights
    # for native geometry, followed by a positive affine denominator.
    d_bounds,g_bounds,p_bounds=(F(50),F(200)),(F(2),F(15)),(F(-5),F(5))
    vertices=tuple((1/d,g/d,p/d)
        for d,g,p in product(d_bounds,g_bounds,p_bounds))
    controls=0
    for d,g,p in ((F(100),F(6),F(3)),(F(50),F(2),F(-5)),
                  (F(175),F(29,7),F(15,13)),(F(200),F(15),F(5))):
        r,v,z=1/d,g/d,p/d
        # Match the vertex order: first d=50 has r=1/50.
        wr=(r-F(1,200))/(F(1,50)-F(1,200))
        wg=(F(15)-g)/13
        wp=(F(5)-p)/10
        weights=tuple(a*b*c for a,b,c in product((wr,1-wr),(wg,1-wg),(wp,1-wp)))
        assert min(weights)>=0 and sum(weights)==1
        assert tuple(sum(w*vertex[j] for w,vertex in zip(weights,vertices))
            for j in range(3))==(r,v,z)
        for coeff in ((1,2,3,4),(-3,F(2,7),5,-9)):
            def numerator(point):
                return coeff[0]+sum(c*t for c,t in zip(coeff[1:],point))
            for lever in (0,1,2):
                den=1+lever*v
                changed=tuple(w*(1+lever*point[1])/den for w,point in zip(weights,vertices))
                values=tuple(numerator(point)/(1+lever*point[1]) for point in vertices)
                actual=numerator((r,v,z))/den
                assert min(changed)>=0 and sum(changed)==1
                assert sum(w*y for w,y in zip(changed,values))==actual
                assert min(values)<=actual<=max(values)
                controls+=1
    return dict(exact_convex_and_positive_fractional_controls=controls,
        geometry_vertices=vertices, sampled_optical_functions_used=False)


def flat_controls(kernel=geometry_wedge_gain_box):
    glasses=(F(13,10),F(3,2),F(1.8))
    bounds=kernel(tuple((n,n) for n in glasses),
        (50,200),(2,15),(0,0),0,source_interval=(0,0))
    expected=[]
    for i,n in enumerate(glasses):
        plate=sum((1/other for other in glasses[i+1:]),F(0))
        lower=(1+3*plate/(200+(2-i)*15))/(n+1)
        upper=(1+3*plate/(50+(2-i)*2))/(n+1)
        lo,hi=bounds['angle_flattened_wedge_gain_intervals'][i]
        assert lo<=lower<=upper<=hi
        assert lower-lo<F(1,10**25) and hi-upper<F(1,10**25)
        expected.append((lower,upper))
    assert bounds['angle_flattened_source_gain_interval']==(1,1)
    assert bounds['angle_flattening_denominator_interval']==(1,1)
    return dict(exact_full_geometry_flat_normalized_gains=expected,
        entire_distance_gap_box_enclosed=True,source_exactly_one=True)


def main():
    vertex,flat=vertex_controls(),flat_controls()
    combined=flat_controls(geometry_monotone_wedge_gain_box)
    assert flat==combined
    paths=[Path(__file__),ROOT/'risley_lattice/broad_wedge_geometry.py',
        ROOT/'risley_lattice/broad_wedge_geometry_monotone.py',
        ROOT/'risley_lattice/monotone_prism_bounds.py',
        ROOT/'risley_lattice/validated_arithmetic.py']
    result=dict(status='PASS',geometry_vertex_controls=vertex,
        flat_optical_algebra_controls=flat,combined_kernel_flat_algebra_controls=combined,
        arbitrary_nonflat_derivative_cover_supplied=False,
        optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output=ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_geometry.json'
    output.write_text(json.dumps(serializable(result),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',exact_vertex_controls=vertex['exact_convex_and_positive_fractional_controls'],
        full_geometry_flat_gain_controls=3,optical_record_evaluations=0)))


if __name__=='__main__':
    main()
