"""Read every saved drive through the original, unmodified full verifier."""
import csv,hashlib,json,gzip,sys,statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'count_frontier_2026_12_23'
sys.path.insert(0,str(PREV))
from certify import audit,ARCHIVE,require
from fast import verify

def read(fn):
    with fn.open() as f:
        return {r['panel']:r for r in csv.DictReader(f)}

def main():
    data=json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    tags=sorted(k for k in data if '_' not in k)
    old=read(PREV/'Minimum.csv')
    baseline=[read(HERE/f'base{i}.csv') for i in (1,2,3)]
    fast=[read(HERE/f'fast{i}.csv') for i in (1,2,3)]
    require(len(tags)==12 and all(sorted(r)==tags for r in baseline+fast+[old]),'inventory')
    require(sum(len(data[t]['grid']) for t in tags)==141897,'pixel count')
    for tag in tags:
        raw=gzip.decompress((HERE/'controls'/(tag+'.json.gz')).read_bytes())
        cmd=json.loads(raw)
        result=audit(tag,data[tag],cmd)
        require(verify(tag,data[tag],cmd)==result,'changed certificate')
        result.update(N=cmd['N'],drive_sha256=hashlib.sha256(raw).hexdigest())
        for table in fast:
            require(all(table[tag][k]==str(v) for k,v in result.items()),'changed new fields')
        for table in baseline:
            require(all(table[tag][k]==v for k,v in old[tag].items()),'changed baseline')
        print(tag,'min',result['minimum'],'upper',result['total_pct_upper'],'%',result['mean_turns'],'turns')
    for name,group in [('baseline',baseline),('variable',fast)]:
        def totals(key):
            return [sum(float(r[key]) for r in table.values()) for table in group]
        print(name, 'seconds', [round(a,5) for a in totals('seconds')],
              'median', round(statistics.median(totals('seconds')),5),
              'commands',int(totals('knots')[0]),'turns',int(totals('mean_turns')[0]))
    print('PASS 12 drives, 141897 points, all fields agree')

if __name__=='__main__': main()
