"""Mutation-safe wrapper preserving the frozen signed-cone arithmetic."""
from pathlib import Path
import hashlib
from conditional_signed_cone import Oracle as BaseOracle,ROOT,digest


class Oracle(BaseOracle):
    def __init__(self,record,*,bits=96):
        super().__init__(record,bits=bits)
        self.sources=dict(self.sources)
        self.sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.binding=digest(dict(record=self.record_binding,prior=self.prior,bits=bits,sources=self.sources))

    def build(self,cell):
        report=super().build(cell)
        report['source_hashes']=dict(self.sources)
        return report
