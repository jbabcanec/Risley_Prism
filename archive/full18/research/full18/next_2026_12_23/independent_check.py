"""Use the earlier independent six-plane ray tracer on the variable-grid controls."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'count_frontier_2026_12_23'/'rank'))
import independent

class DriveFiles:
    def __truediv__(self,name):
        return HERE/('fast1.csv' if name=='Minimum.csv' else name)

if __name__=='__main__':
    independent.ROOT=DriveFiles()
    independent.audit(.5 if '--half' in sys.argv else 1/64)
