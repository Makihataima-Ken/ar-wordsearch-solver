# T6 — Core vision algorithms from scratch

The modules in `ar_wordsearch/scratch/` use NumPy only and are not called by the application. `experiments/exp_scratch.py` compares each with the OpenCV function on the example sheet (`data/examples_essential/en_example_2_photo/photo.jpg`: the frame, its 768×768 warped grid and its cells). Numbers are in `results/scratch.csv`.

## Results

| Algorithm | Case | Agreement with OpenCV | Ours | OpenCV |
|---|---|---|---|---|
| Homography, normalized DLT | 4 frame corners of the example | corner positions differ by 1.2e-6 px | 0.1 ms | 0.005 ms |
| Homography, RANSAC | 200 points, 0.5 px noise, 0 / 30 / 50 % outliers | identical inlier mask in all three; error against the true H 0.05 / 0.10 / 0.11 px (OpenCV 0.05 / 0.10 / 0.12) | 3 / 7 / 16 ms | 0.3 / 0.5 / 1.8 ms |
| Perspective warp, bilinear | grid of the example to 768×768 | mean difference 0.0002 gray levels, largest 1 | 67 ms | 0.5 ms |
| Template matching, NCC | 20 cells 64×64 against 32×32 templates | largest response difference 9e-7, same peak in 20 of 20 | 2.5 ms | 0.03 ms |
| Erode, dilate, opening, closing | 3×3 and 5×5, 10 cells and the full warp | 0 differing pixels | 0.7–2.4 ms | 0.07–0.14 ms |
| Connected components | 4- and 8-connectivity, 10 cells and the full warp (147 components) | same count and same partition in 11 of 11 images | 16 ms | 0.9–2.9 ms |

The results are the same as OpenCV's to within rounding. The speed is not: OpenCV is 6 to 130 times faster, because it runs compiled, vectorized loops with fixed-point arithmetic, while ours pays for NumPy temporaries (warp, NCC) or a Python loop over pixel runs (components).

## Questions

**Why normalize the points before the DLT?** The unknowns are multiplied by terms such as `u·x` (about 10^6 for pixel coordinates), `x` (10^3) and `1`. The columns of the system then differ by six orders of magnitude and the smallest singular vector is dominated by rounding error. Moving the centroid to the origin and scaling the mean distance to √2 makes all columns comparable. In our test with coordinates around 4000–7000 the normalized solution reprojects to better than 1e-4 px.

**Why four points, and why RANSAC?** A homography has 8 degrees of freedom and each point pair gives 2 equations, so 4 pairs determine it. With more pairs the DLT is a least-squares fit, and one wrong match can pull the solution anywhere, because squared error has no upper limit. RANSAC fits many minimal 4-point samples and keeps the model most points agree with; the wrong matches never enter the final fit. With an inlier share w the chance that a sample is clean is w^4, so 50 % outliers need about 83 rounds for 99.5 % confidence and 30 % need about 20. Our implementation stops early by this rule.

**Why inverse and not forward warping?** Pushing each input pixel through H gives non-integer positions in the output: some output pixels receive no value (holes where the image is stretched) and others several. Inverse mapping visits every output pixel once and asks where it comes from, so the output is complete by construction. The source position lies between four pixels; bilinear interpolation weights them by distance. Nearest neighbor would shift letter edges by up to half a pixel, which is visible in 20 px letters.

**Why does our warp differ from OpenCV by one gray level in places?** OpenCV rounds the interpolation weights to 1/32 of a pixel (fixed-point tables); ours uses floating-point weights. The mean difference is 0.0002 gray levels.

**Why does NCC tolerate lighting changes better than SSD?** Take a window `I` and a relit copy `a·I + b` (gain a > 0, offset b). The sum of squared differences to the template changes with both a and b, so a shadow raises the SSD of the right position, possibly above that of a wrong position in a well-lit region. Zero-mean NCC subtracts the window mean (removes b) and divides by the window's standard deviation (removes a), so the score is exactly the same. Our test confirms it: the response for `0.4·I + 60` equals the response for `I` to 1e-6. The limits: NCC does not help when the light changes inside the window, and it is undefined on flat windows (we return 0 there).

**How do integral images help in NCC?** The denominator needs the sum and the sum of squares of every window. An integral image gives any window sum with four lookups, independent of the window size, so the denominators of all positions cost O(image) instead of O(image × template). The numerator still needs the full correlation; ours computes it with one tensor product over sliding windows.

**Opening and closing: what are they for here?** Opening (erode then dilate) removes bright details smaller than the kernel and keeps the rest at its size; closing (dilate then erode) fills dark gaps smaller than the kernel. The project uses a large gray-level closing to estimate the paper background (letters are small dark details and disappear) and closings with long thin kernels to erase printed cell lines. At the image border OpenCV pads with the neutral value, so the border neither eats nor creates ink; ours does the same, which is why the results are bit-identical.

**How does two-pass labelling work, and why union-find?** Pass 1 scans row by row and gives each foreground run a provisional label, reusing the label of a touching run in the row above. A "U" shape gets two labels before the scan reaches the bottom where its arms meet; at that point the two labels are recorded as equivalent. Union-find stores these equivalences as trees and answers "which class is this label in" in nearly constant time (with path compression). Pass 2 replaces each provisional label by the final number of its class. 8-connectivity counts diagonal neighbors and 4-connectivity does not: two pixels touching at a corner are one component with 8 and two with 4 (tested).
