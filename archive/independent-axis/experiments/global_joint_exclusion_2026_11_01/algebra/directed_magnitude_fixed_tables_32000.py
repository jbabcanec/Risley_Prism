"""Exact sine table for closed .00125 Hz cells and sixteen phase bins."""
from pathlib import Path
from fractions import Fraction as F
import json,time
import directed_magnitude_fixed_tables_16000 as previous
from risley_lattice.validated_arithmetic import DyadicContext
ROOT=previous.ROOT;HERE=previous.HERE;RECORD=previous.RECORD;ROWS=previous.ROWS
Q=1<<30;PERIOD=32000;OUT=HERE/'directed_magnitude_tables_32000'
sha=previous.sha;digest=previous.digest;encode=previous.encode;pack_rows=previous.pack_rows


def sine_table(bits):
    ctx=DyadicContext(bits);exact={0:0,8000:Q,16000:0,24000:-Q};result=[]
    for r in range(PERIOD):
        if r in exact:result.append((exact[r],exact[r]));continue
        value=ctx.sincos_turns(F(r,PERIOD))[0]
        result.append((max(-Q,(Q*value.lower).__floor__()),min(Q,(Q*value.upper).__ceil__())))
    return tuple(result)


def sources():
    result=previous.sources();result[str(Path(__file__).relative_to(ROOT))]=sha(__file__);return result


def metadata(record,table):
    y,eta,prior,R,qualified=previous.parent.record_contract(record)
    return dict(schema='exact_directed_magnitude_32000_tables.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),record_file_sha256=sha(RECORD),original_prior=prior,source_hashes=sources(),
        fixed_scale=Q,sine_turn_period=PERIOD,generation_precision_bits=128,
        sine_layout=dict(path='sin32000_i64le.bin',rows=PERIOD,columns=['lower','upper'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(OUT/'sin32000_i64le.bin')),
        row_layout=dict(path=str(ROWS.relative_to(ROOT)),relative_to='workspace_root',rows=22750,
            columns=['axis','k','l','observed_sign','observed_difference_lower_fixed'],dtype='signed_int64_little_endian',header_bytes=0,sha256=sha(ROWS)),
        original16000_certificate_sha256=sha(previous.OUT/'certificate.json'),observation_rows_reused_byte_for_byte=True,
        wedge_sine_index=1600,wedge_sine_upper_fixed=table[1600][1],speed_bin_n_range=(-2800,2799),
        speed_bin_native_interval='[n/800,(n+1)/800]',phase_bins_per_prism=16,
        mean_angle_phase_offsets=[(-1600+200*p,-1400+200*p) for p in range(16)],
        quarter_turn_indices=(8000,24000),Y_cosine_shift=8000,
        qualified_samples_by_axis=[dict(axis=a,samples=list(qualified[a])) for a in (0,1)],output_strip_abs_upper=R,eta=eta,
        speed_child_rule='[n/400,(n+1)/400] is the union of [(2n+b)/800,(2n+b+1)/800], b=0,1',
        closed_speed_children_per_parent=8,optical_caps_must_be_checked_by_consumer=True,
        actual_exclusions_proved=False,global_recovery_proved=False)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    started=time.perf_counter();record=json.loads(RECORD.read_text());previous.parent.record_contract(record)
    rows=previous.parent.old.observation_rows(record)
    if ROWS.read_bytes()!=pack_rows(rows,5):raise ValueError('Observed row bytes changed')
    table=sine_table(128)
    if pack_rows(table[::2],2)!=(previous.OUT/'sin16000_i64le.bin').read_bytes():raise ValueError('Refined table does not preserve every old sine endpoint')
    OUT.mkdir();(OUT/'sin32000_i64le.bin').write_bytes(pack_rows(table,2));proof=metadata(record,table)
    (OUT/'certificate.json').write_text(json.dumps(proof,indent=2,default=encode)+'\n')
    print(json.dumps(dict(sine_rows=PERIOD,certificate_sha256=sha(OUT/'certificate.json'),seconds=time.perf_counter()-started,actual_exclusions_proved=False)),flush=True)


if __name__=='__main__':main()
