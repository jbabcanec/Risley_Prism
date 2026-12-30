> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/signed_native512_full_beam/README.md)

# Matched two-sided beam preparation

This preserves exactly the 512 labels and ordering of the completed
`signed_native512` selection. The only new restrictions are intersections of
native beam coordinates 14 and 15 with the independently proved two-sided
zero-face bounds. All original scopes, wedge bounds and unselected labels
remain recorded; no generating parameters or candidate enter selection.

The exact selection builder, full proof ancestry, two-sided theorem replay,
and six scope-corruption controls passed. The selection SHA256 is
`48092d1d093396b0cd232e590a006738ebe06a3a8da771d7e77ad74dfee2ed32`.
The source is `signed_native_selection_full_beam.py`, SHA256
`196e8a268c7c58a531e36ab208f25cc968849dd4e4a589babe81fe33337df68a`.

No native contractor run was launched for this cohort. A stronger signed
global scan became available during preparation; the next native experiment
will select from that scan's independently verified survivors instead of
spending time on potentially excluded old labels. These files establish a
necessary request transformation, not further exclusions or global recovery.
