"""Construct and check an integer target with a sharp unattained threshold."""
from math import factorial
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F

if __package__:
    from . import width, diameter
else:
    import width, diameter
I,q,S,sq = width.I,width.q,width.S,width.sq

def angles(n):
    """Taylor enclosures after quarter-turn reduction."""
    assert n%4==0
    tau=q('6.2831853071','6.2831853072')
    coeff=[q(F((-1)**(i//2),factorial(i))) for i in range(32)]
    assert F('1.571')**31*S<factorial(31) and F('1.571')**32*S<factorial(32)
    result=[]
    for j in range(n):
        a,b=divmod(j,n//4)
        t=tau*q(F(b,n))
        c,d=coeff[30],coeff[31]
        for i in range(28,-1,-2):
            c,d=coeff[i]+sq(t)*c,coeff[i+1]+sq(t)*d
        c,d=c+I(-1,1),t*d+I(-1,1)
        result.append(((c,d),(-d,c),(-c,-d),(d,-c))[a])
    return result

def rounded(v):
    j=(v.l+v.h+S)//(2*S)
    assert max(v.h-j*S,j*S-v.l)*10000<5001*S
    return j

def cloud():
    if not __debug__: raise RuntimeError("assertions required")
    W=width.check()
    width.third()
    n=256
    # Closure sec. 5.3 bounds on the signed Jacobian columns in radians.
    assert F('.188')*(82+225*F('1.18')/F('.895')**3)<86
    assert F('.207')*(62+225*F('1.104')/F('.895')**3)<86
    assert 200+15+3+F('.325')*F('18.5')<225
    assert 2*F('.5001')**2<F('.708')**2
    assert F(86*44,7*n)+F('.708')<F('2.97')
    e=69*q(2).sqrt()-W/2
    assert e.l*100>297*S and e.h*100<298*S
    A,B=width.A,width.B
    z=width.optimal(12)
    z.update(Q=sq(B),a=B)
    C=q(0)
    for i in (1,-1):
        z.update(c=q(i),d=q(i),y=q(1),u=i*B,v=i*B,l=-i*A,m=-i*A)
        C+=width.support(12,tight=False,**z).v/2
    axis=q(1)/q(2).sqrt()
    result={(-69,-69),(69,69)}
    dirs=angles(n)
    for i,(c,s) in enumerate(dirs):
        z.update(c=c,u=c*B,l=-c*A)
        for j in range(-n//4,n//4+1):
            d,t=dirs[(i+j)%n]
            z.update(d=d,v=d*B,m=-d*A,y=dirs[j][0])
            T,L,U=width.support(12,tight=False,terms=True,**z)
            x=T*B-C+L*c+U*d
            y=L*s+U*t
            result.add((rounded((x-y)*axis),rounded((x+y)*axis)))
    hit=diameter.exact_contact(result)
    assert hit and hit['reason']=='alignment_and_opposition'
    assert hit['squared_separation_mm2']==str(8*69*69)
    return sorted(result),e

def report(write=False):
    rows,e=cloud()
    data=('x_mm,y_mm\n'+''.join(f'{x},{y}\n' for x,y in rows)).encode()
    path=Path(__file__).with_name('IntegerContact.csv')
    if write:
        path.write_bytes(data)
    else:
        assert data==path.read_bytes().replace(b'\r\n',b'\n')
    print(len(rows),"integer points")
    print("unattained threshold in mm",e.l/S,e.h/S)
    print("SHA256 (LF)",sha256(data).hexdigest())
    print(diameter.exact_contact(rows))

if __name__=='__main__':
    import sys
    report(sys.argv[1:]==['--write'])
