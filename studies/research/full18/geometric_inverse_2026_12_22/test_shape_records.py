"""Clock-free shared-hardware equations at multiple points, including interval input."""
import unittest
from .shape_records import compile_records,Q,j
from research.full18.window_inverse_2026_12_22 import smt

def aligned(k):
    """Exact rational positive-kick co-rotation. Common phases yield a circle."""
    fixed=dict.fromkeys(j.PARAMETERS,0)
    fixed.update(n1=1,n2=1,n3=1,d=100,g=8,cx=2,cy=-3)
    r=Q(0)
    for i in range(1,k+1):
        t=Q(i,60)
        den=Q(29,10)
        n,h=(den+r*r/den)/2,(den-r*r/den)/2
        q,z=2*t/(1+t*t),(1-t*t)/(1+t*t)
        a=(q-r)/(h-z)
        if not (0<a<Q(".32") and Q("1.4")<n<Q("1.55") and z-a*q>0):
            raise ArithmeticError("invalid rational fixture")
        fixed["n"+str(i)]=n
        fixed["w"+str(i)]=1
        fixed["a"+str(i)]=a
        r=q
    (zero,R),_,jet=j.graph(fixed,2,axis=1)
    if zero or jet!=(0,-1/(2*R)):
        raise ArithmeticError("unexpected circle jet")
    rows=[dict(x=2+R,y=-3,axis=1,jet=[0,-1/(2*R)]),
          dict(x=2,y=-3+R,axis=0,jet=[0,-1/(2*R)])]
    return rows,fixed


class MultijetCompiler(unittest.TestCase):
    def test_exact_shared_orbits(self):
        for k in (1,2,3):
            rows,f=aligned(k)
            for i in range(1,4):
                f[f"a{i}_at_1"]=0
                f[f"b{i}_at_1"]=f[f"a{i}"]
            for i,row in enumerate(rows):
                p=f.copy()
                if i:
                    for tag in "123":
                        p["a"+tag]=0
                        p["b"+tag]=f["a"+tag]
                axis=row["axis"]
                (u,v),_,coeff=j.graph(p,2,axis=axis)
                x,y=((v,u) if axis else (u,v))
                self.assertEqual((x+f["cx"],y+f["cy"]),(row["x"],row["y"]))
                self.assertEqual(list(coeff),row["jet"])
            text=compile_records(rows,k,fixed=f,model=True)
            self.assertEqual(text.count("(declare-const w1 Real)"),1)
            self.assertNotIn("w1_at_1",text)
            self.assertIn("(declare-const a3_at_1 Real)",text)
            self.assertEqual(text.count("("),text.count(")"))

    def test_position_only_and_errors(self):
        rec=[dict(x=[0,1],y=[-1,0]),dict(x="1/3",y=1)]
        text=compile_records(rec,2)
        self.assertIn("(check-sat)",text)
        self.assertNotIn("(or (= w1 (- 1))",text)
        self.assertRaises(ValueError,compile_records,[],1)
        self.assertRaises(ValueError,compile_records,rec,0)
        self.assertRaises(ValueError,compile_records,rec,3,fixed={"w1_at_1":0})
        self.assertRaises(ValueError,compile_records,[dict(x=[0,-1],y=0)],1)
        self.assertRaises(ValueError,compile_records,[dict(x=1,y=2,axis=2)],1)
        self.assertRaises(ValueError,compile_records,[dict(x=1,y=2,jet=4)],1)

    @unittest.skipUnless(smt.Z3.exists(),"project Z3 unavailable")
    def test_z3_unknown_second_orientation(self):
        f=dict.fromkeys(j.PARAMETERS,0)
        f.update(a3=Q(128,1029),w3=1,n1=1,n2=1,n3=Q(3,2),d=20,g=1,cx=2,cy=-3)
        R=Q(1280,1023)
        a=dict(x=2+R,y=-3,axis=1,jet=[0,-1/(2*R)])
        b=dict(x=2,y=-3+R,axis=0,jet=[0,-1/(2*R)])
        def check(target,status):
            result=smt._run(compile_records([a,target],1,fixed=f),5000)
            self.assertEqual(result["status"],status)
        check(b,"SAT")
        check(dict(b,jet=[[-1,0],[-1,0]]),"SAT")
        check(dict(b,jet=[0,-1/(2*R)+Q(1,10**20)]),"UNSAT")
        check(dict(b,y=b["y"]+Q(1,10**20)),"UNSAT")
