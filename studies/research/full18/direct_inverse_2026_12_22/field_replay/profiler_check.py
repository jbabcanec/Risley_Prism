"""Check observed profiler markers and a separate duplicate-path diagnostic.

Read only the published PDF, the archived panels and the original proposals.
Use --save to create profiler_check.json once. Default operation checks its contents.
"""
import argparse
import json
from hashlib import sha256
import replay as r
from replay import field, fitz, np, profile, Q, require
from scipy.spatial import cKDTree

OUT = r.HERE / "profiler_check.json"


def path_data(drawings, panel):
    a, b, c, d = panel
    centers, edges = [], []
    for obj in drawings:
        rect = obj["rect"]
        if not (a < (rect.x0+rect.x1)/2 < b and c < (rect.y0+rect.y1)/2 < d):
            continue
        if obj["type"] == "fs" and obj["fill"] == (1,0,0) and all(it[0] == "c" for it in obj["items"]):
            centers.append([(rect.x0+rect.x1)/2, (rect.y0+rect.y1)/2])
        if obj["type"] == "s" and obj["color"] == (1,0,0):
            edges.extend([[tuple(it[1]),tuple(it[2])] for it in obj["items"] if it[0] == "l"])
    def pixels(rows):
        return (np.asarray(rows)-[a,c])*profile.SCALE - .5
    return pixels(centers), pixels(edges)


def near_segments(grid, segments, radius):
    """Mark pixels within radius of the specified line segments."""
    if not len(segments):
        return np.zeros(len(grid),dtype=bool)
    lo, hi = segments.min(axis=1)-radius, segments.max(axis=1)+radius
    tree = cKDTree(grid)
    found = np.zeros(len(grid),dtype=bool)
    for lo0,hi0,(a,b) in zip(lo,hi,segments):
        ii = tree.query_ball_point((lo0+hi0)/2, np.linalg.norm(hi0-lo0)/2+1e-8)
        if not ii:
            continue
        v = b-a
        z = grid[ii]-a
        k = np.clip((z@v)/max(1e-18,v@v),0,1)
        found[ii] |= np.linalg.norm(z-k[:,None]*v,axis=1) <= radius
    return found


def connector_filter(i, markers, edges, pts, pitch):
    half = len(markers)//2
    repeated = np.array_equal(markers[:half], markers[half:])
    continuous = np.array_equal(edges[:-1,1],edges[1:,0])
    info = dict(printed_markers=len(markers), ink_pixels=len(pts), removed=0,
                repeated_halves=repeated, continuous_stroke=continuous)
    if not repeated:
        return pts,info
    jumps = np.linalg.norm(np.diff(markers,axis=0),axis=1)
    join, within = jumps[half-1], np.delete(jumps,half-1).max()
    info.update(join_px=round(float(join),6), max_other_px=round(float(within),6))
    if not continuous or join <= within:
        return pts,info
    # Use the last and first encounters with the respective marker disks.
    mid = len(edges)//2
    before = np.flatnonzero(np.linalg.norm(edges[:mid,0]-markers[half-1],axis=1) <= 4.)
    after = np.flatnonzero(np.linalg.norm(edges[mid:,0]-markers[half],axis=1) <= 4.)
    require(len(before) and len(after),"missing inter-copy contact")
    left,right = int(before[-1]),mid+int(after[0])
    meta = r.read(profile.DEST/f"panel{i}_calibration.json")
    xy = np.asarray(pts,float)*[1,-1]/float(pitch)+list(map(float,meta["origin"]))
    grid = xy.round()
    require(np.max(np.abs(xy-grid)) < 1e-6,"grid registration mismatch")
    candidate = near_segments(grid,edges[left:right],1.5)
    # Leave marker disks, including their fringe, and other strokes intact.
    keep = cKDTree(markers).query(grid[candidate])[0] <= 4.
    keep |= near_segments(grid[candidate],np.concatenate([edges[:left],edges[right:]]),1.5)
    remove = candidate.copy()
    remove[candidate] = ~keep
    info.update(edge_start=left, edge_end_exclusive=right, removed=int(remove.sum()),
                removed_integer_xy=grid[remove].astype(int).tolist())
    return [p for p,discard in zip(pts,remove) if not discard],info


def check(points,seed,pitch,radius2):
    m = field.measure(points,seed["turns_then_static"],seed["shift"],tol=".0001")
    lo,hi = map(Q,m["hausdorff_mm"])
    require(400*hi**2<=radius2 or 400*lo**2>radius2,"ambiguous metric")
    return dict(metric=m, pass_5pct=400*hi**2<=radius2,
                H_equivalent_px=r.outward(lo/pitch,hi/pitch))


def run():
    r.field_audit.audit()
    old=r.read(r.OUTPUT)
    targets={k:(p,t) for k,p,t in field.targets()}
    with fitz.open(profile.PAPER) as pdf:
        drawings=pdf[17].get_drawings()
    rows={}
    for i,panel in enumerate(profile.PANELS,1):
        key=f"T{i}"
        seed=old["masks"][key]
        pts,pitch=targets[key+"_image"]
        cloud=targets[key+"_cloud"][0]
        rad2=max(x*x+y*y for x,y in pts)
        require(seed["metric"]==field.measure(pts,seed["turns_then_static"],seed["shift"],tol=".0006"),
                "original receipt mismatch")
        markers,edges=path_data(drawings,panel)
        keep,info=connector_filter(i,markers,edges,pts,pitch)
        a=check(cloud,seed,pitch,rad2)
        b=check(keep,seed,pitch,rad2)
        rows[key]=dict(original_input_sha256=seed["metric"]["input_sha256"], pitch_mm=str(pitch),
                       tolerance_mm_squared=str(rad2/400), tolerance_px=float(rad2)**.5/20/float(pitch),
                       markers=a, ink_with_seam_rule=b, path=info)
        print(key,"marker H px",a["H_equivalent_px"],"ink H px",b["H_equivalent_px"],
              "limit px",rows[key]["tolerance_px"],"removed",info["removed"],flush=True)
    return dict(pdf_sha256=sha256(profile.PAPER.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.save:
        with OUT.open("x",encoding="utf-8") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    else:
        require(result==r.read(OUT),"receipt mismatch")
        print("Profiler reassessment passed.")
