"""Find a signed radial walk whose union covers all target points.
The proposal code can use floats. Only independent replay decides acceptance.
"""
from polar import *


def paths(mask,cost,direction):
    N,L=mask.shape
    mid=L//2
    D=np.full(mask.shape,np.inf,np.float32)
    D[:,mid]=0
    good=np.where(mask,cost,np.inf)
    indices=range(N) if direction==1 else range(N-1,-1,-1)
    for k in range(50):
        before=D[-1 if direction==1 else 0].copy()
        for i in indices:
            z=D[(i-direction)%N]
            r=z.copy()
            np.minimum(r[1:],z[:-1],out=r[1:])
            np.minimum(r[:-1],z[1:],out=r[:-1])
            np.minimum(D[i],r+good[i],out=D[i])
        if np.array_equal(before,D[-1 if direction==1 else 0]):
            return D
    raise ValueError('distance iteration budget exhausted')

def path(D,i,j,direction):
    N,L=D.shape
    values=[int(j)]
    while j!=L//2:
        i=(i+direction)%N
        low=max(j-1,0)
        j=low+int(np.argmin(D[i,low:j+2]))
        values.append(int(j))
        if len(values)>50*N:raise ValueError('path budget')
    return values

def plan(tag,N=4096,margin=.024):
    p,h,r2=read(tag)
    return plan_points(p,h,float(r2)**.5/20,N,margin)

def plan_points(points,pitch,tolerance,N=4096,margin=None):
    if margin is None:
        margin=98.304/N
    h=float(pitch)
    if h<=0 or float(tolerance)<=margin or not len(points):
        raise ValueError('empty target, invalid pitch or insufficient margin')
    cloud=cc(np.array(points,float))/h,h,float(tolerance)/h
    P,R,W,Z,mask,cost=graph(cloud,N,margin)
    origin=-1
    if not mask[:,len(Z)//2].all():
        origin=int(np.argmin(abs(P)))
        P,R,W,Z,mask,cost=graph(cloud,N,margin,P[origin])
    if not mask[:,len(Z)//2].all():
        raise ValueError('no central path in grid')
    A=paths(mask,cost,1)
    B=paths(mask,cost,-1)
    ii,jj=np.nonzero(np.isfinite(A)&np.isfinite(B))
    coords=W[ii]*Z[jj]
    d,idx=cKDTree(xy(coords)).query(xy(P))
    if max(d)>=R-margin:
        raise ValueError('unreachable at plan budget',np.max(d),R)
    mid=len(Z)//2
    stack=[]
    left=np.arange(len(P))
    # First cover the farthest missing point of the current scan.
    gap=abs(P).copy()
    while len(left):
        k=left[np.argmax(gap[left])]
        i,j=int(ii[idx[k]]),int(jj[idx[k]])
        L=path(A,i,j,-1)
        U=path(B,i,j,1)
        seq=L[::-1]+U[1:]
        start=(i-len(L)+1)%N
        q=Z[seq]*W[(start+np.arange(len(seq)))%N]
        stack.append((start,seq))
        gap[left]=np.minimum(gap[left],cKDTree(xy(q)).query(xy(P[left]))[0])
        left=left[gap[left]>=R-margin]
        if len(stack)>1000:raise ValueError('bad cover')
    # Concatenate walks. The centre state can wait for the next free phase.
    seq=[mid]
    while stack:
        end=(len(seq)-1)%N
        k=min(range(len(stack)),key=lambda k:(stack[k][0]-end)%N)
        first,seg=stack.pop(k)
        seq.extend([mid]*((first-end)%N))
        seq.extend(seg[1:])
    seq.pop()
    seq.extend([mid]*(-len(seq)%N))
    assert seq and seq[0]==mid
    return dict(version='co-rotation-1',N=N,anchor=origin,
                offsets=[int(j-mid) for j in seq])

if __name__=='__main__':
    import time
    (HERE/'controls').mkdir(exist_ok=True)
    data=json.loads(gzip.decompress((OLD/'coordinates.json.gz').read_bytes()))
    for tag in sys.argv[1:] or sorted(t for t in data if '_' not in t):
        start=time.time()
        cmd=plan(tag)
        data=json.dumps(cmd,separators=(',',':')).encode()
        (HERE/'controls'/(tag+'.json.gz')).write_bytes(gzip.compress(data,mtime=0))
        print(tag,len(cmd['offsets'])//cmd['N'],cmd['anchor'],len(data),round(time.time()-start,2),flush=True)
