"""Source-bound gain-lower foundations and outward first768 proposer input."""
from amplitude_phase import *
import first_face_output_upper_v5 as kernel
import math
OUT=HERE/'first_face_upper_v5_768';OUT.mkdir(exist_ok=True)


def outer(value,upper):
    value=F(value);v=float(value)
    if (F(v)<value if upper else F(v)>value):v=math.nextafter(v,math.inf if upper else -math.inf)
    return v


record=json.loads(RECORD.read_text());basis=kernel.foundations(record);domain=kernel.rays.domain(96)
S,C=kernel.rays.face_bounds(96);root=[(outer(a,False),outer(b,True)) for a,b in domain]
values=(outer(S,True),outer(C,False),outer(basis['output_radius'],True))
text='FIRST_FACE_UPPER_V5\n'+'\n'.join(a.hex()+' '+b.hex() for a,b in root)+'\n'+' '.join(v.hex() for v in values)+'\n'
if (OUT/'input.tsv').exists():raise FileExistsError(OUT/'input.tsv')
metadata=dict(foundations=basis,exact_auxiliary_domain=domain,outward_binary_root=root,
    face_s_upper=values[0],face_c_lower=values[1],output_radius_upper=values[2],bits=96,
    input_sha256=hashlib.sha256(text.encode()).hexdigest(),
    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'first_face_upper_v5_768_ibex.cpp')},
    original_record_sha256=sha(RECORD),derivative_coordinate='first projected face sine',derivative_cap=768,
    positive_gain_lowers=basis['positive_gain_lowers'],complete_exact_certificate_emitted=False,global_recovery_proved=False)
(OUT/'input.tsv').write_text(text,newline='\n')
save(OUT/'input.json',metadata)
print(json.dumps(dict(input_sha256=metadata['input_sha256'],kernel_sha256=sha(Path(kernel.__file__)),output=str(OUT))),flush=True)
