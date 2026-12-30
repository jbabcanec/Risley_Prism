"""Certificate for the low-order unordered multijet rank theorem in shape.md.

Only arithmetic from jets_rank is needed. The Taylor columns B below are
relative phase changes and A contains the shared physical variables. The
first k-1 B rows and the whole [B,A] give the two nonzero minors used in
the Wronskian reduction. Coefficients are Taylor coefficients, so the
nonzero determinants omit row factorials.
"""
from itertools import combinations
from math import isqrt
from . import jets_rank as ref


def reduced(slots):
    """Return effective shared variable count after origin and rate gauges."""
    k=len(slots)
    return 2*k+10-(min(slots)-1)-int(k==1)


def chart(slots):
    slots=tuple(slots)
    config,_,_=ref.witness(slots)
    n=len(slots)-1
    r=reduced(slots)
    names,mat=ref.normal_matrix(slots,n+r)
    columns=dict(zip(names,zip(*mat)))
    A={key:columns[key] for key in ("tx","ty","bx","by","d","cx","cy")}
    if n:
        A["g"]=columns["g"]
    for j in range(min(slots),4):
        A["n"+str(j)]=columns["n"+str(j)]
    B={}
    for j in slots:
        tag=str(j)
        a,b=(ref._field(config[c+tag]) for c in "ab")
        x,y=(columns[c+tag] for c in "ab")
        A["slope"+tag]=ref._sum(ref._scale(x,a),ref._scale(y,b))
        if j!=slots[-1]:
            A["w"+tag]=columns["w"+tag]
            B["phase"+tag]=ref._sum(ref._scale(x,-b),ref._scale(y,a))
    ref._check(len(B)==n and len(A)==r,"parameter count")
    return B,A


def certify(slots):
    B,A=chart(slots)
    n,r=len(B),len(A)
    basis={**B,**A}
    rows=list(zip(*basis.values()))
    bminor=ref._minor(B,[row[:n] for row in rows[:n]])[1] if n else 1
    full=ref._minor(basis,rows)[1]
    ref._check(bminor*full % ref.P!=0,"singular basis")
    return n,r,bminor,full


def dimension(slots,samples,order):
    """Image dimension with one independent phase tuple per regular germ."""
    if samples<1 or order<0 or not isinstance(order,int) or not isinstance(samples,int):
        raise ValueError("positive integer sample count and nonnegative integer order required")
    return min(samples*(order+2),len(slots)*samples+reduced(slots))


def report():
    ref._check(ref.P>2 and all(ref.P%i for i in range(2,isqrt(ref.P)+1)),"prime modulus")
    for k in range(1,4):
        for slots in combinations((1,2,3),k):
            yield slots,certify(slots)


if __name__=="__main__":
    for slots,result in report():
        print(slots,*result)
