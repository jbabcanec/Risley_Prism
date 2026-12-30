"""Copy source provenance on output, preserving frozen amplitude-band arithmetic."""
from pathlib import Path
from amplitude_phase import Oracle as BaseOracle,ROOT,sha
class Oracle(BaseOracle):
 def __init__(self,record):
  super().__init__(record)
  self.sources=dict(self.sources)
  self.sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
 def build(self,cell):
  solver,query,report=super().build(cell)
  report['source_hashes']=dict(self.sources)
  return solver,query,report
