"""Two active, balanced co-rotating Snell scan with a signed radial control."""
from atlas import *
from scipy.ndimage import distance_transform_edt

def base(N,J):
    x=np.array([0.,1.,-1.,0.,.30,.32222,0.,-.25,.25,1.,1.55,1.55,200.,4.,0.,0.,0.,0.])
    return trace(x,np.arange(-J,J+1)/(5*N),1.)

def graph(cloud,N,margin=.02,origin=0j):
    P,h,e=cloud
    P=P*h-origin
    R=h*e
    J=int((max(abs(P))+R+.07)*5*N/(2*np.pi*69))+1
    Z=base(N,J)
    W=np.exp(2j*np.pi*np.arange(N)/N)
    mask=np.empty((N,2*J+1),bool)
    cost=np.empty(mask.shape,np.float32)
    M=int(max(max(abs(P)),max(abs(Z)))/h)+50
    if M>4096:
        raise ValueError('raster budget')
    screen=np.ones((2*M+1,2*M+1),bool)
    px=np.rint(P/h)
    screen[px.real.astype(int)+M,px.imag.astype(int)+M]=False
    d=distance_transform_edt(screen)*h
    tree=cKDTree(xy(P))
    for i in range(0,N,256):
        z=W[i:i+256,None]*Z[None,:]
        a=np.rint(z/h)
        test=d[a.real.astype(int)+M,a.imag.astype(int)+M]
        m=R-margin
        close=np.abs(test-m)<1.5*h
        test[close]=tree.query(xy(z[close]))[0]
        mask[i:i+len(z)]=test<=m
        cost[i:i+len(z)]=.12+(test/R)**2
    return P,R,W,Z,mask,cost
