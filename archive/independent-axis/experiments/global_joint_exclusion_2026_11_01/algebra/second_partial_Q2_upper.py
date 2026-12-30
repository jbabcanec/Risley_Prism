"""Upper-support adapter for the independently checked exact Qbar2 kernel."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import second_partial_Q2 as kernel
from native_direction_caps import ROOT

enclosure=kernel.enclosure


def foundations(record,face=1,*,bits=96,target=F(384)):
    proof=kernel.foundations(record,face,bits=bits,target=target)
    proof['uniform_partial_upper']=proof.pop('uniform_partial_lower')
    proof['schema']='second_partial_correlated_Qbar2_upper_foundation.v1'
    proof['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return proof
