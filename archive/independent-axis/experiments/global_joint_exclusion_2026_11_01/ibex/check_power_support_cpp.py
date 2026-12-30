"""Independent rational vertex checks of the actual C++ weak-dual routine."""
from build_run import *
from fractions import Fraction as F
import random,itertools,math

directory=HERE/'power_support_controls'
if directory.exists():raise FileExistsError(directory)
directory.mkdir();randomizer=random.Random(20261102);fixtures=[];wire=[]
for k in range(120):
    box=[(F(-randomizer.randrange(1,30),8),F(randomizer.randrange(1,30),8)) for _ in range(5)]
    coefficients=[F(randomizer.randrange(-25,26),8) for _ in range(5)]
    A=[[F(randomizer.randrange(-20,21),8) for _ in range(5)] for _ in range(9)]
    weights=[F(randomizer.randrange(-40,41),16) for _ in range(9)]
    intervals=[]
    for i in range(9):
        intervals.append((None if (k+i)%3==0 else F(-randomizer.randrange(1,40),4),F(randomizer.randrange(1,40),4)))
    orientation=-1 if k%2 else 1
    def vertex_support(point):
        value=sum(c*x for c,x in zip(coefficients,point))
        for row,w,(lo,hi) in zip(A,weights,intervals):
            w*=orientation
            if w>0 and lo is None:continue
            value+=w*((lo if w>0 else hi)-sum(a*x for a,x in zip(row,point)))
        return value
    # Enumerating the complete finite vertex set is independent of the
    # sign-based interval multiplication used by the C++ support routine.
    exact=min(vertex_support(point) for point in itertools.product(*box))
    fixtures.append(exact)
    line=[str(orientation),*(float(v).hex() for pair in box for v in pair),*(float(v).hex() for v in coefficients)]
    for row,w,pair in zip(A,weights,intervals):line.extend([*(float(v).hex() for v in row),float(w).hex(),'-inf' if pair[0] is None else float(pair[0]).hex(),float(pair[1]).hex()])
    wire.append(' '.join(line))
request=directory/'fixtures.tsv';request.write_text(str(len(wire))+'\n'+'\n'.join(wire)+'\n')
source=directory/'probe.cpp'
source.write_text('''#define main archived_power_cover_main
#include "../shared_power_lp_cover.cpp"
#undef main
int main(int argc,char**argv){
 std::ifstream in(argv[1]);int count;in>>count;PowerProjection power;
 for(int k=0;k<count;k++){
  int orientation;in>>orientation;IntervalVector box(5);Vector c(5),weights(9);Matrix A(9,5);IntervalVector ranges(9);
  for(int j=0;j<5;j++){double lo=number(in),hi=number(in);box[j]=Interval(lo,hi);}
  for(int j=0;j<5;j++)c[j]=number(in);
  for(int i=0;i<9;i++){for(int j=0;j<5;j++)A[i][j]=number(in);weights[i]=number(in);double lo=number(in),hi=number(in);ranges[i]=Interval(lo,hi);}
  std::cout<<std::hexfloat<<power.support(c,weights,A,ranges,box,orientation)<<"\\n";
 }
 return 0;
}
''')
binary=directory/'probe'
command=['g++','-std=c++17','-O2','-frounding-math','-ffloat-store','-msse3',str(source),'-o',str(binary),
    '-I'+str(IBEX/'include'),'-I'+str(IBEX/'include/ibex'),'-I'+str(IBEX/'include/ibex/3rd'),'-I'+str(RUNTIME/'unpacked/usr/include'),
    '-L'+str(IBEX/'lib'),'-Wl,-rpath-link,'+str(RUNTIME/'unpacked/usr/lib/x86_64-linux-gnu'),'-libex']
p=subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
if p.returncode:raise RuntimeError(p.stderr)
p=subprocess.run([str(binary),str(request)],env=env,capture_output=True,text=True,timeout=10)
if p.returncode:raise RuntimeError(p.stderr)
actual=[F(float.fromhex(v)) for v in p.stdout.splitlines()]
if len(actual)!=len(fixtures) or any(a>b for a,b in zip(actual,fixtures)):raise ArithmeticError('C++ interval support exceeded independent exact vertex minimum')
if any(b-a>F(1,10**9) for a,b in zip(actual,fixtures)):raise ArithmeticError('Support regression is insufficiently discriminating')
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
proof=dict(status='PASS',actual_cpp_support_checks=len(actual),independent_exact_rational_vertices=len(actual)*32,
    arbitrary_nonstationary_positive_and_negative_weights=True,unbounded_row_lower_endpoints=True,both_weight_orientations=True,
    cpp_source_sha256=sha(HERE/'shared_power_lp_cover.cpp'),control_source_sha256=sha(__file__),probe_source_sha256=sha(source),probe_binary_sha256=sha(binary),
    fixture_sha256=sha(request),maximum_lower_bound_slack=str(max(b-a for a,b in zip(actual,fixtures))),global_recovery_proved=False)
(directory/'controls.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
