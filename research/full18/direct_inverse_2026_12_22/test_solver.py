from . import local,solver,battery
from .solver import inverse
from fractions import Fraction as Q
from copy import deepcopy
from pathlib import Path
import subprocess,unittest,json,sys,tempfile
import numpy as np


class DirectInverse(unittest.TestCase):
    def test_local_scope_and_order(self):
        p=[(1,2),(3,6),(5,4)]
        for depth in [0,4,10]:
            q=local.compile_smt(p,.3,depth)
            self.assertEqual(q,local.compile_smt(p[::-1]+p,.3,depth))
            self.assertEqual(q.count("(sourceZ Real)"),1)
            self.assertLess(q.index("(forall ((targetX Real)"),q.index("(anchor1x Real)"))
            self.assertLess(q.index("(reverse Bool)"),q.index("(forall ((digit0 Bool)"))
            self.assertLess(q.index("(forall ((digit0 Bool)"),q.index("(sourceZ Real)"))
        self.assertRaises(ValueError,local.compile_smt,p,-.1)
        self.assertRaises(ValueError,local.compile_smt,p,.2,-1)
        self.assertRaises(ValueError,local.compile_smt,p,.2,0,3)

    @unittest.skipUnless(local.smt.Z3.exists(),"requires optional SMT backend")
    def test_syntax_and_decisions(self):
        for depth in (0,5,17):
            q=local.compile_smt([(1,0),(1,1)],".01",depth)
            data=q.replace("(check-sat)","(get-info :version)")
            z=subprocess.run([str(local.smt.Z3),"-in","-smt2"],input=data,text=True,
                             capture_output=True,timeout=20)
            self.assertEqual(z.returncode,0,z.stdout+z.stderr)
        fixed=dict(tx=0,ty=0,bx=0,by=0,screen=20,gap=1,shiftx=0,shifty=0,
                   home1x=0,home1y=0,home2x=0,home2y=0,home3x=Q(128,1029),
                   home3y=0,n1=1,n2=1,n3=Q(3,2),step3x=1,step3y=0)
        for x,result in ((Q(1280,1023),"SAT"),(0,"UNSAT")):
            d=local.decide([(x,0)],".01",0,2,4000,fixed=fixed)
            self.assertEqual(d["status"],result)
            self.assertTrue(d["restricted"])
            self.assertFalse(d["independently_verified"])

    def test_arc_nesting(self):
        rng=np.random.default_rng(410235)
        # Every actual admissible arc gives an allowed local motion at each hit.
        for _ in range(60):
            v=rng.uniform(-1,1,3)*10**rng.uniform(-4,5)
            s=min(.5,np.pi/(3*max(abs(v))))
            rho=max(abs(np.exp(1j*s*v)-1))
            t=rng.uniform(0,1)
            self.assertLessEqual(max(abs(np.exp(1j*v*t)-1)),2*rho+1.e-9)
            direction=1 if t<.5 else -1
            self.assertTrue(0<=t+s*direction<=1)
            for j in range(5):
                z=np.exp(1j*s*v/2**j)
                self.assertGreaterEqual(min(z.real),.5-1.e-10)
                np.testing.assert_allclose(z**(2**j),np.exp(1j*s*v),atol=1.e-10)

    def test_stationary_and_disconnected(self):
        for p,expect in (([(2,1)],"MINIMUM"),([(2,1),(3,2)],"NO")):
            a=solver.recover(p,".1")
            self.assertEqual(a["result"]["status"],expect)
            self.assertTrue(solver.verify(p,".1",None,a))
            self.assertFalse(solver.verify(p,".09",None,a))

    def test_deliverable(self):
        p=[(float(np.cos(a)),float(np.sin(a))) for a in np.arange(128)*np.pi/64]
        a=solver.recover(p,".08")
        self.assertTrue(solver.verify(p,".08",None,a))
        self.assertEqual(a["design"]["count"],1)
        self.assertEqual(len(a["design"]["example_hardware"]),18)
        b=deepcopy(a)
        b["design"]["slots"][0]["home_deg"]+=15.
        self.assertFalse(solver.verify(p,".08",None,b))
        b=deepcopy(a)
        b["result"]["witness"]["duration_s"]="100"
        self.assertFalse(solver.verify(p,".08",None,b))

    def test_image_roundtrip(self):
        from PIL import Image,ImageDraw
        image=Image.new("L",(151,151))
        ImageDraw.Draw(image).ellipse((21,21,129,129),outline=255,width=2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"ring.png"
            image.save(p)
            data=solver.run(p)
            self.assertEqual(data["scale"],"normalized")
            self.assertEqual(data["result"]["upper_count"],1)
            self.assertTrue(solver.verify(*inverse.input_data(p,None),data))
            self.assertFalse(solver.verify(*inverse.input_data(p,None,".04"),data))


if __name__=="__main__":
    unittest.main()
