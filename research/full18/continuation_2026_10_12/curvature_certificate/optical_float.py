"""Floating proposals for the preserved coupled-vector exact optical circuit.

All derivatives are with respect to x=(theta-theta0)/0.001.  These arrays
are numerical proposals only, never interval certificates.  Native order
and optical arithmetic match native_box_guards_chord_center.py.
"""
import numpy as np

D = 18
SCALE = 0.001
COORDS = ['N1_Hz','N2_Hz','N3_Hz','a1_deg','a2_deg','a3_deg',
          'phi1_deg','phi2_deg','phi3_deg','n1','n2','n3',
          'beta_x_deg','beta_y_deg','b_x','b_y','g','d']


def center():
    return np.array([.05,.35,2.45] + [np.degrees(np.arcsin(.1))]*3
                    + [0.]*3 + list(np.sqrt([17/8,233/125,13/5]))
                    + [np.degrees(np.arctan(1/3)),0,1,2,3,100])


class Jet:
    """Vectorized value, gradient and Hessian forward differentiation."""
    def __init__(self, v, g=None, h=None):
        self.v = np.broadcast_to(np.asarray(v, dtype=float), (200,))
        self.g = np.zeros((200,D)) if g is None else g
        self.h = np.zeros((200,D,D)) if h is None else h

    @classmethod
    def var(cls, value, i):
        obj=cls(value);obj.g[:,i]=SCALE
        return obj

    def __add__(self, other):
        if not isinstance(other,Jet):other=Jet(other)
        return Jet(self.v+other.v,self.g+other.g,self.h+other.h)
    __radd__=__add__

    def __neg__(self):return Jet(-self.v,-self.g,-self.h)
    def __sub__(self,other):return self+-other
    def __rsub__(self,other):return -self+other

    def __mul__(self,other):
        if not isinstance(other,Jet):
            a=np.broadcast_to(np.asarray(other,dtype=float),(200,))
            return Jet(self.v*a,self.g*a[:,None],self.h*a[:,None,None])
        gg=self.g[:,:,None]*other.g[:,None,:]
        return Jet(self.v*other.v,
                   self.g*other.v[:,None]+other.g*self.v[:,None],
                   self.h*other.v[:,None,None]+other.h*self.v[:,None,None]+gg+gg.transpose(0,2,1))
    __rmul__=__mul__

    def unary(self,v,d1,d2):
        return Jet(v,self.g*d1[:,None],
                   self.h*d1[:,None,None]+self.g[:,:,None]*self.g[:,None,:]*d2[:,None,None])

    def __pow__(self,k):
        return self.unary(self.v**k,k*self.v**(k-1),k*(k-1)*self.v**(k-2))
    def __truediv__(self,other):
        if not isinstance(other,Jet):return self*(1/np.asarray(other,dtype=float))
        return self*other**-1
    def __rtruediv__(self,other):return self**-1*other
    def sin(self):return self.unary(np.sin(self.v),np.cos(self.v),-np.sin(self.v))
    def cos(self):return self.unary(np.cos(self.v),-np.sin(self.v),-np.cos(self.v))
    def tan(self):
        t=np.tan(self.v);s=1+t*t
        return self.unary(t,s,2*t*s)


def optical(theta=None):
    theta=center() if theta is None else np.asarray(theta)
    pars=[Jet.var(v,i) for i,v in enumerate(theta)]
    N=pars[:3];w=[v*np.pi/180 for v in pars[3:6]]
    phi=[v*np.pi/180 for v in pars[6:9]];n=pars[9:12]
    t=[(v*np.pi/180).tan() for v in pars[12:14]]
    b=pars[14:16];g,d=pars[16:18];rho=sum(v*v for v in t)
    Q=1+rho;nsq=[v*v for v in n]
    X=t[:];p=[b[a]+6*t[a] for a in range(2)]
    times=np.arange(200)/20
    for j in range(3):
        ang=N[j]*(2*np.pi*times)+phi[j]
        e=w[j].sin();sqden=1-e*e
        tilt=e/sqden**.5
        u=[tilt*ang.cos(),tilt*ang.sin()]
        Dj=1/sqden
        rad=nsq[j]+(nsq[j]-1)*rho if j==0 else nsq[j]*Q-sum(v*v for v in X)
        H=rad**.5;P=H-sum(u[a]*X[a] for a in range(2))
        delta=P*P-Dj*(nsq[j]-1)*Q;E=delta**.5
        c=(nsq[j]-1)*Q/(P+E)
        Z=H-c;Xn=[X[a]+u[a]*c for a in range(2)]
        A=3+sum(u[a]*p[a] for a in range(2))
        pe=[p[a]+X[a]*A/P for a in range(2)]
        ell=g if j<2 else d
        ext=ell-sum(u[a]*pe[a] for a in range(2))
        p=[pe[a]+Xn[a]*ext/Z for a in range(2)];X=Xn
    # Real-coordinate record: [sample0.x,sample0.y,sample1.x,...].
    return (np.stack([v.v for v in p],axis=1).reshape(400),
            np.stack([v.g for v in p],axis=1).reshape(400,D),
            np.stack([v.h for v in p],axis=1).reshape(400,D,D))

