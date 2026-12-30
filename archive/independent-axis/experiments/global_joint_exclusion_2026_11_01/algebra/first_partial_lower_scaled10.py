"""Use the proved positive H conversion while pursuing the stronger lower10."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import first_partial_lower_scaled as previous


def foundations(record,face=0,*,bits=96,target=F(10)):
    if F(target)!=10:raise ValueError('This separate proof pursues lower10')
    proof=previous.foundations(record,face,bits=bits,target=target)
    proof['source_hashes'][str(Path(__file__).relative_to(previous.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return proof


def enclosure(cell,face,R,*,bits=96):
    old=previous.previous.enclosure(cell,face,R,bits=bits)
    if old['kind']!='bounded' or old['partial_lower']>=10:return old
    new=previous.scaled_enclosure(cell,bits=bits)
    if new['kind']=='nonphysical':return new
    if new['kind']=='bounded' and new['partial_lower']>old['partial_lower']:return new
    return old
