"""Compare the same measured panels across all fit families.

The continuous scores are read from interval receipts. Independently check
the D3 finalist at higher precision and on a uniformly sampled physical
time grid with direct angle-by-angle Snell evaluations.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import replay as R
from replay import Q, read, np, fit, require
import clock_bounds as cb
import clock_study as study
import apparatus as ap
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent


def resample(row, count=2049):
    """Invert the monotone clock at uniform times in a single realized cycle."""
    time, spec=row["schedule"],row["proposal"]
    x=np.array(spec["x"])
    w=2*np.pi*np.arange(1,spec["order"]+1)
    A,B=np.array(spec["sin"]),np.array(spec["cos"])
    c=float(Q(time["time_coefficient"]))
    def delta(s):
        t=np.outer(s,w)
        return np.sin(t)@A+np.cos(t)@B
    tau=np.linspace(0,1,count)
    l=np.zeros_like(tau)
    h=np.ones_like(tau)
    for _ in range(52):
        y=(l+h)/2
        greater=y+c*(delta(y)-B.sum())>tau
        l,h=np.where(greater,l,y),np.where(greater,y,h)
    s=(l+h)/2
    F=delta(s)
    Ft=np.cos(np.outer(s,w))@(A*w)-np.sin(np.outer(s,w))@(B*w)
    T=time["duration_seconds"]
    error=np.max(abs(s+c*(F-B.sum())-tau))
    require(error<1.e-12,"time inverse")
    angles=x[None,6:8]+s[:,None]*x[None,:2]+F[:,None]
    rate=(x[None,:2]+Ft[:,None])/(1+c*Ft[:,None])/T
    ratio=rate*T/x[:2]
    require(np.all(np.abs(rate)<=3.5+1.e-11) and np.all(ratio>0),"speed")
    require(np.max(abs(ratio-1))<=time["ripple_upper"]+1.e-10,"speed enclosure")
    require(np.allclose(angles[-1]-angles[0],x[:2],rtol=0,atol=1.e-11),"turn count")
    # Direct differentiation-free Snell evaluation using the actual rotor
    # angles, with no use of the common-rotation shortcut used by the fit.
    test=x.tolist()
    test[0]=test[1]=0.
    test[6],test[7]=angles.T
    pos,ok,*_=fit._rays(test,s,False)
    require(ok.all(),"optical traversal")
    base=fit.forward(x,s)
    v=(base[:,0]+1j*base[:,1])*np.exp(2j*np.pi*F)
    agreement=max(abs(v-pos[:,0]-1j*pos[:,1]))
    require(agreement<1.e-9,"rotation identity")
    return tau*T,angles,rate,pos+spec["shift"],agreement


def high_precision(pts,pitch,row):
    model=row["proposal"]
    m=cb.measure(pts,model["x"],model["shift"],[model["sin"]]*2,
                 [model["cos"]]*2,tol=pitch/200,bits=112)
    lo,hi=map(Q,m["hausdorff_mm"])
    require(400*hi**2<=max(a*a+b*b for a,b in pts),"failed precision check")
    for key in ("points_to_curve_mm","curve_to_points_mm","hausdorff_mm","rms_points_mm"):
        a,b=m[key]
        c,d=row["interval"][key]
        require(a<=d and b>=c,"interval mismatch")
    t,angles,rate,pos,err=resample(row,65537)
    y=np.asarray(pts,float)
    a=cKDTree(y).query(pos)[0].max()/float(pitch)
    b=cKDTree(pos).query(y)[0].max()/float(pitch)
    dense=max(a,b)
    # This serves as a separate numerical check, never the acceptance test.
    gap=float(max(np.linalg.norm(np.diff(pos,axis=0),axis=1)))/float(pitch)
    require(float(lo/pitch)-gap<=dense<=float(hi/pitch)+gap,"dense check")
    return dict(h_px=R.outward(lo/pitch,hi/pitch),receipt=m,
                samples=len(t),grid_directed_px=[a,b],observed_turns=(angles[-1]-angles[0]).tolist(),
                min_turns_per_second=rate.min(axis=0).tolist(),
                max_turns_per_second=rate.max(axis=0).tolist(),
                max_direct_rotation_error_mm=err)


def write_csv(headers,rows):
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\n")
    w.writerow(headers)
    w.writerows(rows)
    return out.getvalue().encode()


def results():
    masks={name:(pts,pitch,r2,x) for name,pts,pitch,r2,x in ap.observations()}
    regular=read(study.OUT)
    extended=read(HERE/"clock_long.json")
    static=read(ap.OUT)["panels"]
    require(set(regular)==set(static)==set(masks),"panel inventory")
    rows=[]
    for name in sorted(regular):
        inp,pitch,r2,x=masks[name]
        for scenario,data,label in [("December",regular,"best"),("Long arm",extended,"long_arm")]:
            if name not in data:
                continue
            src=data[name]
            a=static[name][label]
            require(src["mask_sha256"]==static[name]["mask_sha256"]==
                    study.digest(inp,pitch),"input comparison")
            require(Q(src["pixel_pitch"])==Q(a["pixel_pitch"]),"calibration")
            sol=src["trials"][src["selected"]]
            require(sol["speed_ok"],"clock outside chosen limits")
            require(sol["proposal"]["x"][:3]==list(x[:3]),"wrong mean")
            speeds=sorted(x[:2],key=abs)
            schedule=sol["schedule"]
            rows.append([name,scenario,src["pixels"],speeds[1]/speeds[0],src["limit_px"],
                         src["trials"][0]["h_px"][1],a["h_px"][1],a["pass_5pct"],
                         sol["proposal"]["order"],schedule["duration_seconds"],
                         100*schedule["ripple_upper"],*sol["h_px"],sol["pass_5pct"],
                         sol["pass_3px"],sol["rms_px"][1]])
    table=write_csv(["panel","hardware","pixels","mean_signed_ratio","five_pct_limit_px",
        "clock_start_H_upper_px","constant_apparatus_H_upper_px","constant_pass_5pct",
        "clock_order","example_seconds","relative_speed_variation_pct_upper","clock_H_lower_px",
        "clock_H_upper_px","clock_pass_5pct","clock_pass_3px","clock_point_RMS_upper_px"],rows)
    for revised in [False,True]:
        tested=[r for r in rows if r[1]=="December" and
                (r[0] not in ("D4","T4") if revised else not r[0].endswith("_adjusted"))]
        require(len(tested)==12,"duplicate panels")
        print("Adjusted" if revised else "Original",len(tested),"constant",sum(r[7] for r in tested),
              "variable",sum(r[13] for r in tested),"3 px",sum(r[14] for r in tested),flush=True)
    d=regular["D3"]
    pts,pitch,_,_=masks["D3"]
    row=d["trials"][d["selected"]]
    independent=high_precision(pts,pitch,row)
    print("D3 high precision",independent["h_px"],"grid",independent["grid_directed_px"])
    t,angles,rate,pos,err=resample(row,301)
    preview=write_csv(["time_s","fast_turns","slow_turns","fast_turns_s","slow_turns_s",
                       "screen_x_model_mm","screen_y_model_mm"],
                      np.round(np.column_stack((t,angles,rate,pos)),11).tolist())
    return {"reconstruction.csv":table,"D3_schedule.csv":preview,
            "D3_precision.json":(json.dumps(independent,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save",action="store_true")
    args=p.parse_args()
    for name,data in results().items():
        out=HERE/name
        if args.save:
            with out.open("xb") as f:
                f.write(data)
        else:
            require(out.read_bytes()==data,"check failed for "+name)
    print("Reconstruction and timing checks passed.")
