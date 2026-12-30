"""Try the same center estimation on finite windows. No turn labels supplied."""
from . import register as r
from .register import HERE, json, argparse
from .holdout import digest

def run(create=False):
    if digest() != (HERE/"holdout/search.sha256").read_text().strip():
        raise RuntimeError("search changed")
    for i in (1, 5, 9, 13):
        tag = f"p{i:02d}"
        src = HERE/"stock/runs"/(tag+".png")
        receipt = HERE/"registration"/(tag+("_restart" if i==13 else "")+".json")
        d = json.loads(receipt.read_text())
        if not r.verify(src,d):
            raise ValueError(tag)
        print("closed",tag,r.summary(d),flush=True)
    for i in (2, 3, 6, 7, 10, 11, 14, 15):
        tag = f"p{i:02d}"
        src = HERE/"stock/runs"/(tag+".png")
        receipt = HERE/"registration"/(tag+"_finite.json")
        if create:
            d = r.solve(src)
            with receipt.open("x",encoding="utf-8") as f:
                json.dump(d,f,indent=1)
        d = json.loads(receipt.read_text())
        if d["source"] != r.observe(src)[1] or d["drop_single"] or d["eps_px"]!="3":
            raise ValueError("changed selection")
        if d["status"]!="UNKNOWN" and not r.verify(src,d):
            raise ValueError("invalid evidence")
        print("finite",tag,r.summary(d),flush=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    run(parser.parse_args().create)
