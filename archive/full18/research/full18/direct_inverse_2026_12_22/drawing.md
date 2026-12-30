# Recover a drawing on Windows

Double-click [Drawing.pyw](Drawing.pyw) in this folder. Keep it inside the Wedge project with the other solver files. It uses the project's Python environment, including Tkinter, Pillow, NumPy, SciPy and scikit-image. If Windows opens the file in an editor, run the following command from the Wedge root.

~~~powershell
python -m research.full18.direct_inverse_2026_12_22.drawing
~~~

1. Choose **Open image** and select a PNG or JPEG with a plain background. Crop out annotations and axes. Transparent areas are composited on white.
2. Enter the scale in millimetres per pixel if known. Blank scale assigns an outer radius of 6 mm. In that mode all lengths use this assumed normalization. The default tolerance is three pixels. You can select millimetres or enter a fraction such as 1/20.
3. Leave contrast blank for automatic foreground selection. A manual threshold between 1 and 255 selects pixels at least that far in brightness from the median border. Higher values select fewer pixels.
4. Click **Recover**. The default includes partial-cycle search. **Basic search only** skips that extra search. **Stop** terminates only the current search. You can also start with a filename and the optional `--basic` switch from the command line.
5. Toggle **Mask** and **Orange path**. Use the wheel or zoom buttons to enlarge the view, drag to pan and double-click to reset. Scroll the results for wedge angles, phases, rates, glass indices, beam and screen geometry. Changing an input setting clears the previous result.
6. Use **Save JSON** with a new filename. Existing files are never replaced. The export is the solver result, including any proof and saved proposals. Keep the image with the record.

## Reading the result

- **Proved minimum** verifies a design and rules out smaller active counts in this model at this tolerance.
- **Verified fit** verifies one design. The lower and upper counts can differ.
- **Unresolved** leaves feasibility open. An orange curve here is a numerical proposal. Its sampled error can miss excursions. Any separate lower bound is marked explicitly.
- **Excluded through three wedges** rules out the entire one-to-three-wedge model at the requested tolerance.

The displayed polyline is for inspection. Verified fit bounds cover the continuous path against every foreground center in both directions. A drawing alone does not determine absolute speed or unique hardware. The example duration makes the proposed rates physically admissible within the model.

To replay a result with evidence from the project root, supply the same image and settings. The command below assumes the default contrast, scale and tolerance.

~~~powershell
python -m research.full18.direct_inverse_2026_12_22.solver scan.png --verify scan-result.json
~~~

For custom settings pass `--mm-per-pixel`, `--threshold` and `--eps` as applicable. The solver command uses millimetres for `--eps`. The exact value appears in the exported `result.epsilon_mm`. A purely unresolved record with no proof has nothing to replay.

