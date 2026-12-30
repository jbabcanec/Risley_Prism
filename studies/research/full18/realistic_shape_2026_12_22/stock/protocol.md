# Stock image protocol

Freeze before search. Use tier 1 seed 20261124, the first two pair and first two triple profiles in the archived November generator. Keep every outcome. Use a 513 × 513 full-field 2-pixel white line on black, 0.085 mm per pixel with the true optical origin at the picture center. Use 32,769 equally spaced beam positions over each scan window, preserving its endpoints. For each hardware setting generate all four rows below.

| Motion | Beam launch |
|---|---|
| Closed reference | Centered, normal |
| Closed reference | Original tilt and offset |
| Original first-to-last exposure window and rates | Centered, normal |
| Original first-to-last exposure window and rates | Original tilt and offset |

The reference modifies only rotor speeds and scan duration. Use 100 seconds and signed turns (5, −3) and (1, 2) for the pairs. Use 4 seconds and signed turns (2, −3, 5) and (−1, 3, 4) for triples. Retain flat glass slots. Use noiseless continuous simulation from the generating scanner for pictures, independent of the noisy spot observations. Test the frozen blind solver at its default 3 pixels, normalization and cap 5. Withhold timestamp, origin shifts, scale, order and hardware from the solver. Record all negatives as unresolved unless accompanied by separate valid geometric evidence. Verify every result before scoring. The decision model presumes centered normal launch and a common closed cycle, so only the first condition directly tests its own intended family.
