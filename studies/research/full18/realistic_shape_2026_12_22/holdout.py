"""New translated and contaminated pictures for the registration follow-up."""
from . import register as r
from .register import np,Path,json,Image,Q
from hashlib import sha256
from PIL import ImageDraw
from scipy.ndimage import gaussian_filter
from research.full18.realizability_2026_12_22.engine.fit import forward

HERE=r.HERE/"holdout"
SEED=40110071


def cases():
    rand=np.random.default_rng(SEED)
    for i,k in enumerate(rand.permutation([1,2,3]*4)):
        k=int(k)
        while True:
            turns=rand.choice(np.arange(1,6),k,replace=False)*rand.choice([-1,1],k)
            if np.gcd.reduce(abs(turns))==1:
                break
        x=np.zeros(18)
        x[:k]=turns/80
        x[3:3+k]=np.tan(np.deg2rad(3+53/60+rand.uniform(-30,30,k)/3600))
        x[6:6+k]=rand.uniform(-.5,.5,k)
        x[9:12]=1.51509
        x[12:14]=rand.uniform(95,130),rand.uniform(6,11)
        x[14:16]=np.tan(np.deg2rad(rand.uniform(-.35,.35,2)))
        x[16:18]=rand.uniform(-.7,.7,2)
        t=np.linspace(0,80,16385)
        positions=forward(x,t)
        if not np.isfinite(positions).all():
            raise ValueError("nonphysical source")
        # Fill the sensor field in the same manner for each simulated scene.
        pitch=np.max(np.linalg.norm(positions,axis=1))/195
        origin=rand.integers(236,277,2)
        px=positions*[1,-1]/pitch+origin
        bg=Image.new("L",(1539,1539),0)
        ImageDraw.Draw(bg).line(list(map(tuple,np.rint(px*3+1).astype(int).tolist())),fill=255,width=8)
        a=np.asarray(bg,float).reshape(513,3,513,3).mean(axis=(1,3))
        profile=np.linspace(.72,.95,513)
        light=11+gaussian_filter(a*profile,.85)
        z=rand.poisson(4*light)/4+rand.normal(0,2.5,light.shape)
        z[int(rand.integers(4,22)),int(rand.integers(4,22))]=255
        yield f"h{i:02d}",Image.fromarray(np.clip(np.rint(z),0,255).astype(np.uint8)),turns.tolist()


def digest():
    return sha256((r.HERE/"register.py").read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def run(create):
    if create:
        HERE.mkdir()
        (HERE/"search.sha256").write_text(digest()+"\n")
    if (HERE/"search.sha256").read_text().strip()!=digest():
        raise ValueError("registration code changed")
    rows=[]
    for tag,img,turns in cases():
        p=HERE/(tag+".png")
        out=HERE/(tag+".json")
        if create:
            img.save(p)
            d=r.solve(p,drop_single=True)
            with out.open("x") as h:
                json.dump(d,h,indent=1)
            print(tag,"saved",flush=True)
        else:
            if Image.open(p).tobytes()!=img.tobytes():
                raise ValueError("image mismatch")
            d=json.loads(out.read_text())
        if d["status"]=="DESIGN" and not r.verify(p,d):
            raise ValueError("bad verification")
        if not create:
            got=[i for i in d.get("path",{}).get("turns",[]) if i]
            correct=any(sorted(got)==sorted(s*t for t in turns) for s in [-1,1])
            rows.append(dict(tag=tag,count=len(turns),design_count=len(got) or None,
                    rates_match=correct,removed=len(d['source']['omitted_xy']),**r.summary(d)))
    return rows


if __name__=="__main__":
    ap=r.argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    a=ap.parse_args()
    for row in run(a.create):
        print(row['tag'],row['count'],row['design_count'],row['rates_match'],row['removed'],row.get("maximum_px"))
