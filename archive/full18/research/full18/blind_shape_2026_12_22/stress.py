"""Second preset battery for designs with unknown magnification and optical settings."""
from . import benchmark as bench
from . import trials,recover
from .benchmark import np,Image,ImageDraw,Path,perf_counter,json,argparse

HERE=Path(__file__).resolve().parent
SEED=20400713


def designs():
    rng=np.random.default_rng(SEED)
    for j,n in enumerate(rng.permutation([1,2,3]*10)):
        k=int(n)
        while True:
            v=rng.choice(np.arange(1,6),k,replace=False)*rng.choice([-1,1],k)
            if np.gcd.reduce(abs(v))==1:
                break
        x=trials._hardware(v.tolist(),rng.uniform(.03,.14,k).tolist(),
                           rng.uniform(-.5,.5,k).tolist())
        x[9:9+k]=rng.uniform(1.32,1.55,k).tolist()
        x[12:14]=[float(rng.uniform(30,80)),float(rng.uniform(1.5,8))]
        yield f"s{j:02d}",x


def draw(x):
    # Standard photography-like magnification chosen by the subject size.
    y=trials._forward(x,np.linspace(0,8,16385))
    scale=240/np.linalg.norm(y,axis=1).max()
    v=np.rint(y*np.array([1.,-1.])*scale+256).astype(int)
    im=Image.new("L",(513,513),0)
    ImageDraw.Draw(im).line([tuple(a) for a in v.tolist()],fill=255,width=2)
    return im


def run(folder,create):
    if create:
        folder.mkdir()
        (folder/"initial_sources.json").write_text(json.dumps(bench._hashes(),indent=2)+"\n",encoding="utf-8")
    scores=[]
    for tag,x in designs():
        picture=folder/(tag+".png")
        path=folder/(tag+".json")
        if create:
            draw(x).save(picture)
        else:
            with Image.open(picture) as im:
                if im.size!=(513,513) or im.tobytes()!=draw(x).tobytes():
                    raise ValueError("image mismatch")
        pts,meta=recover.image_points(picture)
        e=3*recover.number(meta["mm_per_pixel"])
        if create:
            start=perf_counter()
            result=recover.solve(pts,e)
            result["image"]=meta
            with path.open("x",encoding="utf-8") as out:
                json.dump(result,out,indent=1)
                out.write("\n")
            print(tag,"saved",round(perf_counter()-start,2),flush=True)
        else:
            result=json.loads(path.read_text(encoding="utf-8"))
        if result["image"]!=meta or ((result["witness"] or result["exclusion"]) and
                                    not recover.verify(pts,e,result)):
            raise ValueError("failed replay for "+tag)
        if not create:
            z=recover.summary(result)
            turns=[int(v*8) for v in x[:3] if v]
            scores.append(dict(id=tag,generated=len(turns),**z,
                               rate_set_matches=bench.key(z["turns"] or [])==bench.key(turns)))
    if create:
        (folder/"final_sources.json").write_text(json.dumps(bench._hashes(),indent=2)+"\n",encoding="utf-8")
    return scores


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predict",type=Path)
    ap.add_argument("--check",type=Path,default=HERE/"stress_results")
    args=ap.parse_args()
    for row in run(args.predict or args.check,bool(args.predict)):
        print(row["id"],row["generated"],row["status"],row["minimum_at_least"],
              row["working_count"],row["turns"],row["rate_set_matches"])
