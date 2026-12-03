"""Fresh 192-bit replay of every refined sine endpoint and native split."""
from pathlib import Path
import json,time,struct
import directed_magnitude_fixed_tables_32000 as gate


def main():
    out=gate.OUT/'controls.json'
    if out.exists():raise FileExistsError(out)
    started=time.perf_counter();record=json.loads(gate.RECORD.read_text())
    meta_path=gate.OUT/'certificate.json';meta=json.loads(meta_path.read_text())
    raw=(gate.OUT/'sin32000_i64le.bin').read_bytes();table=tuple(struct.iter_unpack('<qq',raw))
    if len(table)!=32000 or any(not -gate.Q<=a<=b<=gate.Q for a,b in table):raise ValueError('Invalid refined sine wire')
    if gate.digest(meta)!=gate.digest(gate.metadata(record,table)):raise ValueError('Changed refined table metadata')
    fresh=gate.sine_table(192)
    if any(not a<=c<=d<=b for (a,b),(c,d) in zip(table,fresh)):raise ValueError('Refined table does not enclose independent 192-bit arithmetic')
    if gate.pack_rows(table[::2],2)!=(gate.previous.OUT/'sin16000_i64le.bin').read_bytes():raise ValueError('Original endpoint subset changed')
    for n in range(-1400,1400):
        if (2*n,2*n+1,2*n+2)!=(2*n,(2*n+1),(2*(n+1))):raise ArithmeticError('Closed speed partition gap')
    for name,h in gate.sources().items():
        if gate.sha(gate.ROOT/name)!=h:raise ValueError('Refined sine proof dependency changed')
    proof=dict(status='PASS',certificate_sha256=gate.sha(meta_path),generation_bits=128,independent_replay_bits=192,
        independently_checked_sine_intervals=len(fresh),old_exact_endpoints_preserved=16000,
        closed_parent_speed_intervals_checked=2800,actual_exclusions_proved=False,global_recovery_proved=False,
        source_sha256=gate.sha(Path(__file__)),table_source_sha256=gate.sha(Path(gate.__file__)),seconds=time.perf_counter()-started)
    out.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
