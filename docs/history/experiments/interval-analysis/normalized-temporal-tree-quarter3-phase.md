> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/normalized_temporal/tree_quarter3_phase/README.md)

# Phase-balanced schedule control

This uses exactly the original quartercell3 OBBT seed and temporal graph.
The new archived kernel changes only branch scheduling: at depths congruent
to two modulo three, it splits the widest remaining native phase coordinate;
other depths retain the original physics weights. Both closed children and
all pending cells are preserved. Depth is logged and independently checked.
The interval primitives and contractor are unchanged. Independent source
audit passes; source and build metadata are archived with the binary.

The 55-second pilot visits 1,728 nodes, empties 34 leaves and retains 1,661
branches. There are 513 phase splits. Remaining seed volume is 18.3606%,
compared with 12.0991% under the earlier schedule. This is a negative matched
scheduling result. It is not exported as a new global proof checkpoint;
the entire logged frontier remains available. Structural/depth checks pass,
while no independent full arithmetic replay of this less effective tree is
claimed.

The original native scope, including all nuisance priors, is in the byte-
identical `scope.json`. No generating truth was used. No paper or frozen
production code was changed.
