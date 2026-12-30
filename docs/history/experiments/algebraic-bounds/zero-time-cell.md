> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/zero_time_cell_README.md)

# Cell-dependent native zero-time contraction

Use `zero_time_cell_guarded.ZeroTimeCellContractor` for new work. The original
`zero_time_cell.py` and its first probe remain frozen for reproducibility.
The guarded version explicitly covers finite-precision corner comparisons.

This contractor uses only the actual Y observation at ideal t=0 and the
original native prior. It accepts a complete18-coordinate native subcell;
speeds, the X beam and X source remain unchanged because that observation
does not depend on them. It does not use a local truth box or fitted nuisance
parameters. The independently recovered candidate appears only in the saved
point-retention control, not in the contractor or its constants.

## Optical enclosure

The entire original-prior Y chain at t=0 is regular because each face sine is
sin(ax_i)*sin(ay_i), with magnitude at most sin18degrees squared. The earlier
source-bound global proof supplies direction and positive gain bounds.

For a cell, each face interval is the outward product of its two sine
intervals. The outgoing horizontal component is increasing in incoming
horizontal component x and face sine s. Its index derivative has the sign
of s. Therefore:

- The lower corner uses x_low,s_low and n_low when s_low>=0, otherwise n_high.
- The upper corner uses x_high,s_high and n_high when s_high>=0, otherwise n_low.

Glass slope x/sqrt(n^2-x^2) is increasing in x. For its lower bound use n_high
when x_low>=0 and n_low otherwise; reverse the index choice for its upper
bound. The air and face slope maps are monotone. The gain enclosure is

    A=(1-m*T)/(1-m*q_glass),

intersected with independently proved positive global gain bounds. The sign
of m*(q_glass-T) safely provides the optional A<=1 or A>=1 refinement.

The exact affine recurrence then propagates the complete signed interval

    P_next=A*(P+3*q_glass)+distance*T.

Ordinary outward interval products handle negative positions and slopes.
The common gap is relaxed independently when bounding products; it is never
fixed to a fitted value. The actual output band is explicitly the frozen
record's `positions[0][1]±eta`, regardless of which full optical samples a
downstream DAG chooses.

## Finite-precision comparison domain

An80-bit enclosure endpoint can lie infinitesimally outside a128-bit bound
from the earlier physical rectangle. Merely reusing that narrower rectangle
would leave a proof-premise mismatch. The versioned guard closes this gap.
Every evaluated comparison corner is required to lie in the broader exact cube

    |x|<=7/10, |s|<=1/10, 13/10<=n<=1801/1000.

Throughout this cube:

    c>99/100, B>109/100, D>10091/10000,
    |q|<=8801/10000<9/10, E>43/100,
    outgoing_vertical>3357/10000.

These inequalities prove the entire comparison path physical before applying
monotonicity. Out-of-domain comparisons fail closed. The guard replay checks
all255 previous cells and564 recorded cuts with identical output intervals
and contracted boxes. Three negative domain controls are refused.

## Exact shaving and replay

`engine.enclose(cell)` returns an outward output interval. Disjointness from
the observation band excludes that complete cell. `engine.contract(cell,
bisections=3,max_evaluations=8,variables=(15,))` performs a bounded search for
excluded lower and upper coordinate slices, retaining safe closed boundaries.
Every deleted slice records its complete native cell and contradicting output
interval. Resource exhaustion retains all unresolved parameter ranges.

`engine.verify_contraction(report,expected_cell=cell)` reconstructs the exact
contractor result and binds the caller's intended input. The proof also applies
the separately verified global beam_y>−5/4 bound. The interval output keeps
its safe closed lower endpoint; exact cells at or below the forbidden endpoint
are excluded by the separate global proof.

## Matched255-cell result

The input is exactly the saved `ibex/early_probe_selection.json` frontier
sample. The baseline is `ibex/early_probe_sparse12.json`; all IDs and input
boxes match. These cells are a fixed subset of a larger retained frontier,
so their percentages are not full-prior coverage percentages.

| Method | Retained fraction of selected native volume | Sum of per-cell retained ratios |
|---|---:|---:|
| Existing interval baseline |0.9698886430|246.9349752181|
| Global beam lower bound only |0.6472511829|163.4220059086|
| Exact monotone cell contractor |0.4786299150|122.6271901013|

The monotone contractor tightens237 cells beyond the global bound. Every
additional change in this probe is a positive lower beam_y bound conditional
on that cell. No complete cell is excluded, and no other coordinate changes.
The whole-prior call still proves only the global−1.25degree lower bound;
this experiment does not prove beam_y positive globally.

The initial13-coordinate probe used79 oracle calls per cell and took19.64s,
with18.36s for exact replay. The fresh beam-only control produces identical
255 output boxes using seven oracle calls per cell. Query plus exact replay
took4.969s in Python. This cheaper configuration is the recommended first
native C++ port. Timing is measured evidence, not a complexity guarantee.

Both mathematical and source audits checked the corner choices, positive gain
bounds, signed propagation and shaving. The main interval backend is porting
the guarded oracle; its own runtime and cover replay evidence are separate.
No global native1/1000 certificate or SOLVED conclusion follows here.
