> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/ibex/signed512_native512/README.md)

# Current signed512 native follow-up

The predecessor is the independently replayed signed-amplitude cover with
71,796 retained speed/sign/eighth-phase labels, receipt SHA256
`88ea5ce6b9094ff0ddaa30e40cd8e587b8077ee44b6fc1403cf6765e38384690`.
Exact amplitude-to-angle and two-sided zero-face beam bounds are composed
with each full original native label. Every other hardware range remains
the original prior unless subsequently contracted by the interval graph.
All unknown angles remain continuous. No candidate or generating parameters
are used in selection.

The deterministic cohort contains 512 labels with the smallest product of
necessary angle widths, ties broken by ordered native key and phase. Its
selection SHA256 is
`18280dd73dd64336ae686806feba0fea43db15b43cd82004f6d3fd3fcbeae761`.
Every unselected label remains represented by the complete predecessor.

The sparse 12-sample graph processed all 512 labels in 13.19 seconds and
excluded 12. The 200-sample graph processed the same first 64 in 37.22 seconds
and excluded five additional labels. Their matched retained-box volume
ratios are 0.999705 and 0.895600, respectively, relative to the same necessary
input boxes. These enclosure-volume ratios are not probabilities. Neither
run contracted a native speed or phase interval, and neither certified a
box to meet the requested recovery accuracy.

The completed strict consumer rederived the native selection and necessary
bounds, rebuilt both graphs, checked all label/box partitions, and freshly
executed every contraction with the archived interval binary. All 17
distinct whole-label exclusions passed. Serialized proof, four corruption
controls, and cache-return isolation also passed. The certificate SHA256 is
`025be32cc6d1c3fd3fcc1e25cd29f606646c3c0de910cf9120887dae4956ee24`;
controls SHA256 is
`e74f321d21192a947900739bcb8770c999f6933b1cc4cecc8f8e755f973db69d`.

Exactly four of these 17 were covered by the earlier native15 proof and
survived the newer signed scan. Thus this result adds 13 exclusions to the
71,792-label union checkpoint, leaving 71,779 labels overall. The full
original-prior recovery problem remains unresolved, and surviving boxes
are not compatibility witnesses. Arithmetic trust remains the archived
directed-interval IBEX kernel, with exact native scope composition and
independently replayed signed-amplitude and zero-face prerequisites.

The subsequent `lp3` experiment is separately gated on this completed
receipt. It will test coupled full-record linear relaxations on the most
contracted surviving native boxes, preserving their original label scopes
and the entire unselected complement.
