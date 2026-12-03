"""Fail-closed reuse of an independently COMPLETED first512 arithmetic proof.

The literal receipt pins are filled only after the full937891-leaf exact replay
and its controls have actually completed. A self-declared completion flag or
caller-supplied hash cannot enable this adapter. The scientific replay is then
a previously checked lemma: this adapter rebuilds its current exact native
basis and all transitive source/artifact bindings, without rerunning its leaves.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys
from native_direction_caps import ROOT,HERE,digest
sys.path.insert(0,str(HERE.parent/'ibex'))
import first_face_upper_v7_certificate as first_gate

DIRECTORY=HERE.parent/'ibex/first_face_upper_v7'
RECEIPT=DIRECTORY/'certificate.json';CONTROLS=DIRECTORY/'controls.json'
# Observed completed937891-leaf exact replay and controls, process exit0.
# These literal receipts are immutable lemmas, not caller-provided trust flags.
FIRST_RECEIPT_SHA='af2f2e3e277b51d3b8e26042eaced6f47b6797fc109968f6cbb24cc336dae3e8'
FIRST_CONTROLS_SHA='db34931881675a82ffdff438a7f16da7fdc633144241ed7319dac7146bc67318'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_first(record):
    if FIRST_RECEIPT_SHA is None or FIRST_CONTROLS_SHA is None:
        raise ValueError('First512 complete exact replay receipt has not been pinned')
    if sha(RECEIPT)!=FIRST_RECEIPT_SHA or sha(CONTROLS)!=FIRST_CONTROLS_SHA:
        raise ValueError('Changed completed first512 receipt or controls')
    certificate=json.loads(RECEIPT.read_text());controls=json.loads(CONTROLS.read_text())
    basis,proposal,_=first_gate.bindings(record,DIRECTORY)
    if any(digest(certificate[k])!=digest(value) for k,value in basis.items()):
        raise ValueError('Completed first512 proof no longer has its original current basis')
    if (certificate['schema']!='exact_first_face_output_strip_upper.v6' or
        certificate['status']!='COMPLETE_POINTWISE_PARTIAL_UPPER' or certificate['face_index']!=0 or
        certificate['complete'] is not True or certificate['pending_cells']!=0 or
        certificate['uniform_partial_bound_proved'] is not True or certificate['every_terminal_leaf_arithmetic_replayed'] is not True or
        certificate['all_physical_scalar_states_in_output_strip'] is not True or certificate['only_actual_record_points_claimed'] is not False or
        certificate['proposer_bounds_used_as_proofs'] is not False or certificate['global_recovery_proved'] is not False or
        certificate['derivative_coordinate']!='projected_face_sine' or F(certificate['uniform_partial_upper'])!=F(512) or
        F(certificate['largest_leaf_upper'])>512):raise ValueError('First512 receipt has wrong proof scope')
    expected=proposal['bounded']+proposal['nonphysical']+proposal['output_infeasible']
    if (certificate['tree_rows']!=proposal['visited'] or certificate['closed_splits']!=proposal['split'] or
        certificate['terminal_leaves']!=expected or expected!=proposal['split']+1 or
        sum(certificate['exact_counts'].values())!=expected or sum(certificate['precision_counts'].values())!=expected):
        raise ValueError('Completed first512 leaf accounting changed')
    position=0
    for chunk in certificate['chunks']:
        if (chunk['first_leaf']!=position or chunk['last_leaf']!=position+chunk['count']-1 or
            chunk['count']<=0 or chunk['failures'] or sum(chunk['exact_counts'].values())!=chunk['count']):
            raise ValueError('Completed first512 receipt has missing or failed chunks')
        position+=chunk['count']
    if position!=expected:raise ValueError('Incomplete completed first512 chunk receipt')
    if (controls['status']!='PASS' or controls['certificate_sha256']!=FIRST_RECEIPT_SHA or
        controls['source_sha256']!=sha(Path(first_gate.__file__)) or controls['terminal_leaves']!=expected or
        digest(controls['exact_counts'])!=digest(certificate['exact_counts']) or
        digest(controls['precision_counts'])!=digest(certificate['precision_counts']) or
        controls['serialized_replay'] is not True or controls['cache_mutation_rejected'] is not True or
        controls['global_recovery_proved'] is not False):raise ValueError('Completed first512 controls changed')
    artifacts=dict(basis['artifact_hashes'])
    artifacts.update({str(RECEIPT.relative_to(ROOT)):FIRST_RECEIPT_SHA,str(CONTROLS.relative_to(ROOT)):FIRST_CONTROLS_SHA})
    return certificate,basis,artifacts
