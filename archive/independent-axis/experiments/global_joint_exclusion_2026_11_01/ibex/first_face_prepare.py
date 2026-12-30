"""Bind the IBEX ray chart to the exact original-record derivative foundations."""
from amplitude_phase import *
import first_face_air_chart_probe as rays
import first_face_order_cover as cover
import math
OUT=HERE/'first_face';OUT.mkdir(exist_ok=True)
def outward(value,upper):
 value=F(value);x=float(value)
 if (F(x)<value if upper else F(x)>value):x=math.nextafter(x,math.inf if upper else -math.inf)
 return x
record=json.loads(RECORD.read_text());basis=cover.foundations(record,'rays');domain=rays.domain(96);S,C=rays.face_bounds(96)
root=[(outward(lo,False),outward(hi,True)) for lo,hi in domain]
source={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'first_face_ibex.cpp')}
text='FIRST_FACE_RAYS_V1\n'+'\n'.join(f'{lo.hex()} {hi.hex()}' for lo,hi in root)+'\n'+outward(S,True).hex()+' '+outward(C,False).hex()+'\n'
(OUT/'input.tsv').write_text(text,newline='\n')
metadata=dict(foundations=basis,exact_auxiliary_domain=domain,outward_binary_root=root,
 face_s_upper=outward(S,True),face_c_lower=outward(C,False),bits=96,
 input_sha256=hashlib.sha256(text.encode()).hexdigest(),source_sha256=source,
 original_record_sha256=sha(RECORD),only_first_face_derivative=True,global_recovery_proved=False)
(OUT/'input.json').write_text(json.dumps(metadata,indent=2,default=encode)+'\n')
print(json.dumps(dict(path=str(OUT/'input.tsv'),input_sha256=hashlib.sha256(text.encode()).hexdigest())))
