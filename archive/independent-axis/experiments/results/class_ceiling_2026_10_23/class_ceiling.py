import json, sys, numpy as np
sys.path.insert(0, r"C:/Users/josep/Dropbox/Babcanec Works/Mathematics/Wedge")
from risley_lattice.model import case_at
f = r"C:/Users/josep/Dropbox/Babcanec Works/Mathematics/Wedge/experiments/results/lisa_2026_09_10/classification_all/cases.jsonl"
rows=[]
with open(f) as h:
    for line in h:
        r=json.loads(line)
        t=np.array(r["truth"]); N=t[0:3]; ax=t[3:6]
        seps=[min(abs(N[i]-N[j]),abs(N[i]+N[j])) for i in range(3) for j in range(i+1,3)]
        imp={k:v["native_impossible"] for k,v in r.get("accuracy_by_noise",{}).items()}
        rows.append(dict(maxax=np.abs(ax).max(), minax=np.abs(ax).min(), minsep=min(seps),
             coll=len(r.get("exact_equal_speed_magnitudes",[]))>0,
             phys=r["physical"]["status"]!="certified_admissible",
             imp5=imp.get("1e-05",False), imp7=imp.get("1e-07",False),
             classes=set(r["classes"]), eta=r.get("native_ambiguity_eta")))
print("failures loaded:", len(rows))
NTOT=669574
# prior fraction by generator sampling (same generator, same clamp)
M=60000
P=np.array([case_at(i) for i in range(M)])
pN=P[:,0:3]; pax=P[:,3:6]
pseps=np.min(np.stack([np.minimum(abs(pN[:,i]-pN[:,j]),abs(pN[:,i]+pN[:,j])) for i in range(3) for j in range(i+1,3)],1),1)
pcoll=np.array([len(set(np.round(np.abs(x),12)))<3 for x in pN])
def frac(mask): return mask.mean()
def cond_prior(maxax=None,minax=None,minsep=None,nocoll=False):
    m=np.ones(M,bool)
    if maxax is not None: m&=np.abs(pax).max(1)<=maxax
    if minax is not None: m&=np.abs(pax).min(1)>=minax
    if minsep is not None: m&=pseps>=minsep
    if nocoll: m&=~pcoll
    return frac(m)
def cond_fail(maxax=None,minax=None,minsep=None,nocoll=False):
    out=[]
    for r in rows:
        ok=True
        if maxax is not None: ok&=r["maxax"]<=maxax
        if minax is not None: ok&=r["minax"]>=minax
        if minsep is not None: ok&=r["minsep"]>=minsep
        if nocoll: ok&=not r["coll"]
        if ok: out.append(r)
    return out
classes=[("C0 full box",{}),
 ("C1 |ax|<=10",dict(maxax=10)),
 ("C2 C1 + no exact collision",dict(maxax=10,nocoll=True)),
 ("C3 C2 + min|ax|>=0.5",dict(maxax=10,nocoll=True,minax=0.5)),
 ("C4 C3 + sep>=0.02 Hz",dict(maxax=10,nocoll=True,minax=0.5,minsep=0.02)),
 ("C5 C3 + sep>=0.05 Hz",dict(maxax=10,nocoll=True,minax=0.5,minsep=0.05)),
 ("C6 C2 + min|ax|>=1 + sep>=0.05",dict(maxax=10,nocoll=True,minax=1.0,minsep=0.05)),
]
print(f"{'class':38s} {'prior%':>7s} {'N_class':>8s} {'fail':>6s} {'rate%':>7s} {'phys':>5s} {'imp1e-5':>7s} {'imp1e-7':>7s} {'open@1e-5':>9s} {'basin-only':>10s}")
for name,kw in classes:
    pf=cond_prior(**kw); fl=cond_fail(**kw)
    n=NTOT*pf; nf=len(fl)
    phys=sum(r["phys"] for r in fl); i5=sum(r["imp5"] for r in fl); i7=sum(r["imp7"] for r in fl)
    openf=sum((not r["phys"]) and (not r["imp5"]) for r in fl)
    basin=sum(r["classes"]=={"basin"} for r in fl)
    print(f"{name:38s} {100*pf:7.2f} {n:8.0f} {nf:6d} {100*(1-nf/n):7.3f} {phys:5d} {i5:7d} {i7:7d} {openf:9d} {basin:10d}")
# ceiling if every non-impossible failure were rescued, at eta=1e-5, in C2 and C4
for name,kw in classes[2:5]:
    pf=cond_prior(**kw); fl=cond_fail(**kw); n=NTOT*pf
    hard=sum(r["phys"] or r["imp5"] for r in fl)
    print(f"{name}: ceiling at eta=1e-5 if all search failures rescued = {100*(1-hard/n):.3f}%  (hard={hard})")
