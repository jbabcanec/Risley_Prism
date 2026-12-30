"""Matched rebuild of the original 12 panel certificates, plus a variable grid."""
import csv, gzip, json, os, sys, time, argparse, hashlib, platform
from pathlib import Path
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'count_frontier_2026_12_23'))
import program, certify, fast
import scipy, numpy

def run(sizes,save=False,margin=98.304):
    data=json.loads(gzip.decompress(certify.ARCHIVE.read_bytes()))
    start=time.perf_counter()
    rows=[]
    for tag,item in sorted(data.items()):
        if '_' in tag: continue
        trial=time.perf_counter()
        P=certify.points(item) if sizes else fast.proposal(item)
        e=float(certify.F(item['original_radius_squared']))**.5/20
        # Keep the requested planning buffer below one third of the allowance.
        for n in (sizes or [n for n in (512,1024,2048,4096) if margin/n<=e/3 or n==4096]):
            try:
                t=time.perf_counter()
                cmd=program.plan_points(P,certify.F(item['pitch']),e,n,margin/n)
                u=time.perf_counter()
                row=(certify.audit if sizes else fast.verify)(tag,item,cmd)
                v=time.perf_counter()
                break
            except (ValueError,AssertionError,RuntimeError,ArithmeticError) as ex:
                print(tag,n,'retry',str(ex)[:140],flush=True)
        else: raise RuntimeError(tag+' unresolved')
        raw=json.dumps(cmd,separators=(',',':')).encode()
        row.update(N=n,drive_sha256=hashlib.sha256(raw).hexdigest())
        print(tag,n,row['mean_turns'],row['total_pct_upper'],round(v-trial,4),flush=True)
        if save:
            out=HERE/'controls'
            out.mkdir(exist_ok=True)
            (out/(tag+'.json.gz')).write_bytes(gzip.compress(raw,mtime=0))
        row.update(read_and_retry=round(t-trial,6),plan=round(u-t,6),verify=round(v-u,6),seconds=round(v-trial,6))
        rows.append(row)
    if len(rows)!=12 or sum(x['points'] for x in rows)!=141897: raise ValueError('inventory')
    print('Measured seconds',sum(x['seconds'] for x in rows),'wall',time.perf_counter()-start,
          'knots',sum(x['knots'] for x in rows),'turns',sum(x['mean_turns'] for x in rows))
    return rows

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--sizes',type=int,nargs='+')
    a.add_argument('--record')
    a.add_argument('--save',action='store_true')
    a.add_argument('--margin',type=float,default=98.304)
    args=a.parse_args()
    print(sys.version,platform.platform(),numpy.__version__,scipy.__version__,args)
    rows=run(args.sizes,args.save,args.margin)
    if args.record:
        with (HERE/args.record).open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
