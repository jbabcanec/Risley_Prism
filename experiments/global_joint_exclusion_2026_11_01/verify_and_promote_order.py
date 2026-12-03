"""One cold exact theorem replay, then the complete integer exclusion replay."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'algebra'),str(HERE/'ibex'),str(HERE/'spectral')]
import record_order_certificate as theorem
import qualified_order_grid as grid


if __name__=='__main__':
    theorem.main()
    grid.main()
