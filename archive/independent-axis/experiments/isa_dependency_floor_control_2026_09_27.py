"""Exact nonoptical controls for the additive-interval mixed-dependence floor."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json


def mixed(values):
    return values[3]-values[2]-values[1]+values[0]


def main():
    root = Path(__file__).resolve().parents[1]
    # A deliberately non-centered rectangle exercises the affine part as
    # well as the nonvanishing mixed remainder.
    xl, xu, yl, yu = map(F, (1, 3, 2, 4))
    cx, cy = (xl+xu)/2, (yl+yu)/2
    rx, ry = (xu-xl)/2, (yu-yl)/2
    corners = [(x, y) for x in (xl, xu) for y in (yl, yu)]
    exact = [x*y for x, y in corners]
    midpoint = [cy*x+cx*y-cx*cy for x, y in corners]
    assert mixed(midpoint) == 0
    assert mixed(exact) == (xu-xl)*(yu-yl)
    residual = [v-m for v, m in zip(exact, midpoint)]
    assert set(residual) == {-rx*ry, rx*ry}
    lower_width = abs(mixed(exact))/2
    assert lower_width == 2*rx*ry
    checked_cells = 0
    rows = []
    for N in (1, 2, 4, 16, 64):
        max_width = F(0)
        for i in range(N):
            a, b = xl+(xu-xl)*i/N, xl+(xu-xl)*(i+1)/N
            for j in range(N):
                c, d = yl+(yu-yl)*j/N, yl+(yu-yl)*(j+1)/N
                # ISA-compatible coordinate-additive enclosure. Positive
                # cx,cy make the affine bounds below exact for the cell.
                lo = cy*a+cx*c-cx*cy-rx*ry
                hi = cy*b+cx*d-cx*cy+rx*ry
                for x in (a, b):
                    for y in (c, d):
                        assert lo <= x*y <= hi
                width = hi-lo
                assert width == lower_width+(cy*(xu-xl)+cx*(yu-yl))/N
                max_width = max(max_width, width)
                checked_cells += 1
        rows.append({"N": N, "pointwise_width": str(max_width),
                     "mixed_floor": str(lower_width)})
    assert rows[-1]["mixed_floor"] == "2"
    source = Path(__file__)
    note = root/"paper/GLOBAL_INVERSION_RESEARCH_2026_09_27.md"
    report = {
        "status": "PASS",
        "rectangle": [str(x) for x in (xl, xu, yl, yu)],
        "mixed_difference": str(mixed(exact)),
        "sharp_width_floor": str(lower_width),
        "cell_controls": checked_cells,
        "grid_controls": rows,
        "scope": "scalar product and coordinate-additive interval representation only",
        "optical_evaluations": 0,
        "isa_solver_implemented": False,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "note_sha256": hashlib.sha256(note.read_bytes()).hexdigest(),
    }
    target = root/"experiments/results/constructive_turbo_2026_09_27/isa_dependency_floor.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
