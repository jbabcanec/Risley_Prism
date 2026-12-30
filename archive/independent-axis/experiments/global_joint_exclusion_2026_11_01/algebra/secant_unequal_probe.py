"""Unequal hypothetical partial caps on the same retained collision sample."""
from secant_magnitude_grid_probe import *

if __name__=='__main__':
    start=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    data=np.array(record['positions'])[:,0];k,l=np.tril_indices(len(data),-1);dy=data[k]-data[l];sign=np.sign(dy);gap=np.abs(dy)-2*record['eta']
    keep=gap>0;k,l,sign,gap=(v[keep] for v in (k,l,sign,gap))
    cube_path=HERE.parent/'ibex/pair_order/cube_1_100_qualified/cube.bin'
    with cube_path.open('rb') as f:M,done=struct.unpack('<II',f.read(8))
    n=M//2;W=(M+63)//64;cube=np.memmap(cube_path,dtype='<u8',mode='r',offset=8,shape=(M,M,W));rng=np.random.default_rng(20261101)
    selected=[];attempts=0
    while len(selected)<1200 and attempts<20000:
        i=int(rng.integers(n));h=int(rng.integers(n));sigma=1 if attempts%2==0 else -1;j=i if sigma==1 else n-1-i
        wedges=(-1,1,1 if attempts%4<2 else -1);ids=[v+(n if s>0 else 0) for v,s in zip((i,j,h),wedges)];attempts+=1
        if (int(cube[ids[0],ids[1],ids[2]//64])>>(ids[2]%64))&1:continue
        selected.append((i,j,h,wedges,sigma))
    caps=((1024,1024,1024),(2048,1024,1024),(4096,1024,1024),(8192,1024,1024),(16384,1024,1024))
    counts={str(c):0 for c in caps};S=np.sin(np.pi/10);examples={str(c):[] for c in caps}
    for i,j,h,wedges,sigma in selected:
        face=[]
        for index,wedge in zip((i,j,h),wedges):
            lo=-3.5+index*.01;a,b=rotor_difference(lo,lo+.01,k,l)
            face.append(S*np.maximum(np.where(sign*wedge>0,b,-a),0))
        for cap in caps:
            upper=sum(c*f for c,f in zip(cap,face));excess=gap-upper;p=int(np.argmax(excess))
            if excess[p]>0:
                counts[str(cap)]+=1
                if len(examples[str(cap)])<8:examples[str(cap)].append(dict(speed_bins=[i,j,h],wedge_signs=wedges,
                    witness_pair=[int(k[p]),int(l[p])],conditional_gap=float(excess[p]),observed_gap=float(gap[p])))
    report=dict(status='CONDITIONAL_NUMERICAL_DIAGNOSTIC_ONLY',tested_retained_cells=len(selected),
        conditional_exclusions_if_directed_caps_proved=counts,examples=examples,
        full_native_phase_and_wedge_magnitude_ranges=True,actual_cells_removed=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        seconds=time.perf_counter()-start,global_recovery_proved=False)
    out=HERE/'secant_unequal_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='examples'}),flush=True)
