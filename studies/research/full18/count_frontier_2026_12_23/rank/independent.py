"""Independent numerical replay of all original masks using vector Snell optics.

Shares no optics, proposal, command interpolation or certificate code. Samples
every tick including its smoothing interval and compares both directed point
distances. Continuum certification remains the job of ../certify.py.

Default smoothing half-width is 1/64 tick. The optional --half-tick mode
tests a wider kernel against the same enclosures. For even random U in
[-1,1] with that density, a 1-Lipschitz wrapped interpolant z satisfies
|E z(i+d+hU)-z(i)| <= E |d+hU|. This expression is convex in d, hence
bounded on [-1/2,1/2] by its endpoint values. Both equal 1/2 for any h
in [0,1/2]. The verification radius 33/64 still encloses each offset.
"""
import argparse
import csv
from fractions import Fraction as F
from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT.parent / "direct_inverse_2026_12_22" / "field_replay"
PHASES = np.array([-.5,-.375,-.25,-.125,-1/64,-1/128,0,1/128,1/64,.125,.25,.375])


def check(test, error):
    if not test:
        raise ValueError(error)


def trace(turns2, turns3):
    """Intersect the actual six planes and transmit by preserving the tangent."""
    ray = np.zeros((len(turns2),3))
    ray[:,2] = 1.
    xyz = np.zeros_like(ray)
    z = 0.
    clearance = np.inf
    for turns,slope,index,air in ((0.,0.,1.,4.),(turns2,.30,1.55,4.),(turns3,.32222,1.55,200.)):
        # Unit direction inside after a flat entrance.
        ray[:,:2] /= index
        ray[:,2] = np.sqrt(1-(ray[:,:2]**2).sum(1))
        # Normal toward air. The exit plane passes through (0,0,z+3).
        normal = np.ones_like(ray)
        normal[:,0] = -slope*np.cos(2*np.pi*turns)
        normal[:,1] = -slope*np.sin(2*np.pi*turns)
        inc = (ray*normal).sum(1)
        check(inc.min()>0,'nonpositive incidence')
        tau = (z+3-(xyz*normal).sum(1))/inc
        clearance = min(clearance,(tau*ray[:,2]).min())
        xyz += tau[:,None]*ray
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        tangent = index*(ray-normal*(ray*normal).sum(1)[:,None])
        disc = 1-(tangent*tangent).sum(1)
        check(disc.min()>0,'total internal reflection')
        ray = tangent+normal*np.sqrt(disc)[:,None]
        check(ray[:,2].min()>0,'nonforward output')
        z += 3+air
        clearance = min(clearance,(z-xyz[:,2]).min())
        xyz += ((z-xyz[:,2])/ray[:,2])[:,None]*ray
    check(clearance>0 and np.isfinite(xyz).all(),'infeasible travel')
    return xyz[:,:2],clearance


def gen(cmd,W):
    check(cmd['version']=='co-rotation-1','command version')
    N,u = cmd['N'],cmd['offsets']
    check(type(N) is int and N>0 and u and len(u)%N==0,'period')
    check(all(type(x) is int and abs(x-u[i-1])<=1 for i,x in enumerate(u)) and u[0]==0,'slope')
    v=np.asarray(u,dtype=float)
    m=np.roll(v,-1)-v
    change=m-np.roll(m,1)
    # For offset x from the nearest knot, the local broken line is
    # u + left*x + change*max(x,0). Convolve on [-W,W]. With s=x/W
    # in [-1,1], integrate (x-W*v)*15/16*(1-v*v)^2 from -1 to s.
    x=PHASES
    s=np.clip(x/W,-1,1)
    mass=.5+15/16*(s-2*s**3/3+s**5/5)
    moment=15/16*(s**2/2-s**4/2+s**6/6-1/6)
    hinge=x*mass-W*moment
    # One carrier turn per second. At knots the peak acceleration
    # is N*max(abs(change))*15/(80*W) turns per second squared.
    acc=N*np.abs(change).max()*15/(80*W)
    path=np.empty((len(v),len(x),2))
    ripple=0.
    clearance=np.inf
    for first in range(0,len(v),4096):
        i=np.arange(first,min(first+4096,len(v)))[:,None]
        left=m[i-1]
        z=v[i]+left*x+change[i]*hinge
        zdot=left+change[i]*mass
        ripple=max(ripple,np.abs(zdot).max()/5)
        t=((i+x)/N).ravel()
        offset=z.ravel()/(5*N)
        spots,travel=trace(t-.25+offset,t+.25-offset)
        clearance=min(clearance,travel)
        path[first:first+len(i)]=spots.reshape(len(i),len(x),2)
    check(ripple<=.2+1e-15,'speed bound')
    return path.reshape(-1,2),ripple,acc,clearance


def audit(width=1/64):
    check(0<width<=.5,'unsupported kernel width')
    data=json.loads(gzip.decompress((FIELD/'coordinates.json.gz').read_bytes()))
    source=json.loads((FIELD/'clock_study.json').read_bytes())
    with (ROOT/'Minimum.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    check(len(rows)==12 and {row['panel'] for row in rows}=={tag for tag in data if '_' not in tag},'inventory')
    total=points=0
    worst=maxr=maxacc=0.
    minimum=np.inf
    print('mask,turns,samples,ripple_pct,peak_acc_turn_s2,min_travel_mm,to_scan_pct,to_data_pct,cert_pct')
    for row in rows:
        tag=row['panel']
        item=data[tag]
        h=F(item['pitch'])
        a,b=map(F,item['origin'])
        raw=[(a+i*h,b+j*h) for i,j in item['grid']]
        points+=len(raw)
        pixel_list=sorted((str(x),str(y)) for x,y in raw)
        digest=sha256(json.dumps([str(h),pixel_list],separators=(',',':')).encode()).hexdigest()
        check(digest==source[tag]['mask_sha256'] and len(raw)==int(row['points']),tag+' archive identity')
        rr=max(x*x+y*y for x,y in raw)
        check(rr==F(item['original_radius_squared']),tag+' radius')
        R=np.sqrt(float(rr))
        P=np.asarray(raw,dtype=float)
        payload=gzip.decompress((ROOT/'controls'/(tag+'.json.gz')).read_bytes())
        check(sha256(payload).hexdigest()==row['drive_sha256'],tag+' control identity')
        cmd=json.loads(payload)
        j=cmd['anchor']
        check(type(j) is int and -1<=j<len(P) and j==int(row['shift_anchor']),tag+' registration')
        path,ripple,acc,clearance=gen(cmd,width)
        if j!=-1:
            path+=P[j]
        turns=len(cmd['offsets'])//cmd['N']
        check(len(cmd['offsets'])==int(row['knots']) and turns==int(row['mean_turns']),tag+' command length')
        to_scan=cKDTree(path).query(P)[0].max()
        to_data=cKDTree(P).query(path)[0].max()
        # Samples include every smoothed knot. Each certified representative
        # therefore has a matching actual time in the sampled collection.
        check(100*to_scan/R<=float(row['target_to_scan_pct_upper']) and
              100*to_data/R<=float(row['scan_to_target_pct_upper']),tag+' directional discrepancy')
        check(max(to_scan,to_data)<=float(F(row['upper_mm'])) and
              400*F(row['upper_mm'])**2<=rr,tag+' discrepancy')
        total+=len(path)
        worst=max(worst,100*max(to_scan,to_data)/R)
        maxr=max(maxr,ripple)
        maxacc=max(maxacc,acc)
        minimum=min(minimum,clearance)
        print(f'{tag},{turns},{len(path)},{100*ripple:.3f},{acc:.0f},{clearance:.6f},'
              f'{100*to_scan/R:.6f},{100*to_data/R:.6f},{row["total_pct_upper"]}',flush=True)
    check(points==141897,'full target count')
    print(f'PASS {points} targets, {total} samples, worst sampled error {worst:.6f}% of radius, '
          f'peak speed change {100*maxr:.3f}%, peak acceleration {maxacc:.0f} turns/s², '
          f'minimum sampled axial clearance {minimum:.6f} mm.')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--half-tick','--half',action='store_true',help='use the optional wider smoothing kernel')
    audit(.5 if cli.parse_args().half_tick else 1/64)
