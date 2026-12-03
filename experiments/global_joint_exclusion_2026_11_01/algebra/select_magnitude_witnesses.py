"""Reproducible scheduling only: exact cells, floating sample-pair proposals."""
from fractions import Fraction as F
from secant_magnitude_grid_probe import *


if __name__ == '__main__':
    start=time.perf_counter()
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());data=np.array(record['positions'])[:,0]
    k,l=np.tril_indices(len(data),-1);dy=data[k]-data[l];sign=np.sign(dy)
    gap=np.abs(dy)-2*record['eta'];keep=gap>0
    k,l,sign,gap=(v[keep] for v in (k,l,sign,gap))
    cube_path=HERE.parent/'ibex/pair_order/cube_1_100_qualified/cube.bin'
    with cube_path.open('rb') as f:M,done=struct.unpack('<II',f.read(8))
    n=M//2;W=(M+63)//64
    cube=np.memmap(cube_path,dtype='<u8',mode='r',offset=8,shape=(M,M,W))
    rng=np.random.default_rng(20261101);selected=[];attempts=0
    while len(selected)<1200 and attempts<20000:
        i=int(rng.integers(n));h=int(rng.integers(n))
        sigma=1 if attempts%2==0 else -1;j=i if sigma==1 else n-1-i
        wedges=(-1,1,1 if attempts%4<2 else -1)
        ids=[v+(n if s>0 else 0) for v,s in zip((i,j,h),wedges)]
        attempts+=1
        if (int(cube[ids[0],ids[1],ids[2]//64])>>(ids[2]%64))&1:continue
        selected.append((i,j,h,wedges,sigma,ids))
    caps=(4096,1024,1024);S=np.sin(np.pi/10);cells=[]
    for i,j,h,wedges,sigma,ids in selected:
        face=[]
        for index,wedge in zip((i,j,h),wedges):
            lo=-3.5+index*.01;a,b=rotor_difference(lo,lo+.01,k,l)
            face.append(S*np.maximum(np.where(sign*wedge>0,b,-a),0))
        upper=sum(c*f for c,f in zip(caps,face));excess=gap-upper;p=int(np.argmax(excess))
        cells.append(dict(speed_bins=[i,j,h],cube_ids=ids,
            speed_intervals=[[str(F(-350+v,100)),str(F(-349+v,100))] for v in (i,j,h)],
            wedge_signs=wedges,signed_pair_relation=sigma,
            phase_intervals=[['-18','18']]*3,
            proposed_witness=dict(axis=0,k=int(k[p]),l=int(l[p]),sign=int(sign[p])),
            numerical_gap=float(excess[p]),numerical_observed_gap=float(gap[p]),
            numerical_upper=float(upper[p]),exact_exclusion_proved=False))
    report=dict(schema='directed_magnitude_cell_schedule.v1',
        status='SCHEDULING_ONLY_NO_EXCLUSIONS',caps=caps,cells=cells,
        selected_cells=len(cells),attempts=attempts,seed=20261101,
        diagnostic_positive_gaps=sum(c['numerical_gap']>0 for c in cells),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256((HERE/'secant_magnitude_grid_probe.py').read_bytes()).hexdigest(),
        record_path=str(record_path.relative_to(ROOT)),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        cube_path=str(cube_path.relative_to(ROOT)),cube_sha256=hashlib.sha256(cube_path.read_bytes()).hexdigest(),
        actual_cells_removed=0,global_recovery_proved=False,seconds=time.perf_counter()-start)
    out=HERE/'secant_magnitude_selected_cells.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cells'}),flush=True)
