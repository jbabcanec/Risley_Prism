# Stock hardware, full images and sampled spots

These are simulations using the [November stock protocol](../../realistic_batch_2026_11_24/README.md). Four different pair and triple settings were each rendered under four conditions. Each condition went through the same [blind image search](../../blind_shape_2026_12_22/README.md) at its default three-pixel allowance, default image-center optical origin and cap of five. No rate, traversal order, generating count, timing, real-world scale or source alignment was supplied.

| Constant-speed motion | Beam | Pairs verified | Triples verified | Outcome |
|---|---|---:|---:|---|
| Simple integer turns over a complete period | Centered normal | 2/2 | 2/2 | All minima proved, signed rate sets agree |
| Same complete period | Original tilt and displacement | 0/2 | 0/2 | Four unresolved |
| Original speeds and finite observation window | Centered normal | 0/2 | 0/2 | Four unresolved |
| Original speeds and finite observation window | Original tilt and displacement | 0/2 | 0/2 | Four unresolved |

**The solver reproduced 4 of 4 in the reference condition and 0 of 12 across the three stress conditions.** These are repeated interventions on four systems. The centered complete scans have certified two-way error bounds of 2.108, 2.122, 2.558 and 2.249 pixels respectively. All generating labels and search outcomes are available in [image_scores.json](image_scores.json). All returned evidence, including exclusions, was checked after saving the predictions.

The interventions show that changing the beam alignment alone or changing the rates and scan window together was sufficient to lose every fit in this small test. It cannot separate the effects of a partial cycle, larger winding numbers and arbitrary speed ratios within the second intervention. No failure here proves that recovery by another solver is impossible.

The lower bounds are specific to centered normal launches and whole cycles. The [first pair with original beam](runs/p01.png) came from two wedges but excluded every centered continuous design with at most two wedges over a full cycle at this allowance and origin. The solver returned UNKNOWN. Reading that lower bound as a third physical wedge would be incorrect.

## Images

| Source | Centered, closed | Original beam, closed | Centered, recorded window | Original beam and window |
|---|---|---|---|---|
| Pair 1 | [P00](runs/p00.png) | [P01](runs/p01.png) | [P02](runs/p02.png) | [P03](runs/p03.png) |
| Pair 2 | [P04](runs/p04.png) | [P05](runs/p05.png) | [P06](runs/p06.png) | [P07](runs/p07.png) |
| Triple 1 | [P08](runs/p08.png) | [P09](runs/p09.png) | [P10](runs/p10.png) | [P11](runs/p11.png) |
| Triple 2 | [P12](runs/p12.png) | [P13](runs/p13.png) | [P14](runs/p14.png) | [P15](runs/p15.png) |

[Protocol](protocol.md) · [Saved fingerprints](runs/freeze.json) · [Image script](pictures.py)

The generator converts the archived source charts into physical settings and checks all original noisy sample positions against their generating bounds before rendering. It samples the December forward implementation densely for the drawings. The original window includes the full modeled continuous motion between the first and last exposure. No line is drawn to close the trace. Blank margins, the two-pixel line width and 0.085 mm input pixel spacing are common across runs. The blind solver rescales each drawing using only its foreground. The returned settings are designs at that normalized scale.

## Sparse inputs

The original 120 sparse archives raised a different problem. A direct exact [connected-component test](disconnected.md) shows that at 10 µm, every original point set breaks into at least 145 disconnected components under both distance conventions. Continuous two-way drawing coverage is therefore impossible for these discrete targets at that allowance. We stopped before optical fitting. The earlier timed fit allowed the spot to travel freely between observations and remains valid.

Run from the Wedge root to regenerate the inputs and verify the stored evidence.

~~~powershell
python -B -m research.full18.realistic_shape_2026_12_22.stock.pictures
python -B -m research.full18.realistic_shape_2026_12_22.stock.sparse
python -B -m unittest research.full18.realistic_shape_2026_12_22.stock.test_sparse -q
~~~
