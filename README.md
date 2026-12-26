# PlaneCheck

A small computer-vision tool for comparing photographs of the same **flat** object: a printed design, poster, sketch or calibration sheet. Given manually selected matching landmarks, PlaneCheck fits a projective transformation, rejects bad matches and renders the photo into the reference image's coordinate system.

A projective transform models perspective (not just rotation and scaling). Four perfect pairs are sufficient in theory, but a wrong click can ruin the result. This tool uses redundant landmarks and reports which observations it actually trusts.

## Run

Python 3.12 was used for local tests. In a fresh environment:

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python planecheck.py demo demo-output
python -m unittest discover -s tests -v
```

The demo generates its own synthetic printed design, perspective-distorted photo and 16 landmark pairs with Gaussian click noise and three deliberately wrong correspondences. Open these files:

- `demo-output/reference.png`: original design
- `demo-output/photo.png`: the angled photo
- `demo-output/result/registered.png`: rectified photo
- `demo-output/result/report.json`: matrix, residuals, inlier/outlier indices and coverage

In the tested demo, the 13 retained pairs have **0.48 px RMS forward error**, all three planted wrong matches (indices 3, 10, 14) are rejected, and 99.8% of the target canvas has source coverage. These are measured on this synthetic case, not accuracy claims for real photography.

## Register a different photo

Choose at least six matching landmarks spread across the same planar surface in both images. More than six is better: corners and widely spaced interior marks are good candidates. Coordinates are pixel centers, with (0,0) at the top-left. Create matches.json using the demo's schema: `source_size` and `target_size` are [width, height]; `source` and `target` are equal-length arrays of [x, y] coordinates, in corresponding order. Start with the generated matches.json and replace the dimensions and coordinates for your photos.

Run:

```sh
python planecheck.py register photo.png matches.json result --threshold 2.5 --seed 7
```

Use a new output directory each time; an existing one is refused. All processing is local.

## How it works

1. Normalize each point cloud to zero centroid and RMS distance sqrt(2). Fit a 3×3 homography using the null space of the direct linear transform (SVD), then denormalize. Reject nearly collinear and rank-deficient samples.
2. RANSAC tests at most 512 distinct four-pair samples by default. The winner has the largest consensus within the threshold (target pixels), with squared inlier error breaking ties. Refit from all consensus pairs and recompute the labels until stable. Require at least 60% and six inliers.
3. Invert the homography and map target pixel centers back into source coordinates; tile rows to bound temporary memory. Bilinear interpolation avoids forward-mapping holes. Pixels outside the photo are transparent. Input images are converted to RGB.
4. Report the residual of each correspondence, reverse error in source pixels and valid-pixel coverage. Reject a horizon crossing the output rectangle rather than producing an unbounded warp.

The candidate loop is O(KN) for K tested samples and N landmarks (each minimal SVD has fixed size); the final SVD is linear in N for a fixed nine-column matrix. Warping is O(W×H). Supported limits: 250 landmarks, 5,000 hypotheses and 16 million pixels per image. Runtime and RAM depend on dimensions; the source and output arrays are still held in memory.

## Limits and failure modes

- A homography only applies to a shared **plane**. Faces, bodies, curved objects, moving fabric, lens distortion and parallax violate the model. This is not a portrait correction or measurement app.
- There is no automatic feature detector. Inputs are paired landmarks; wrong matches can produce a plausible but incorrect consensus, especially with repeating patterns.
- Inlier residual measures how well clicked points fit the model, not how accurate every output pixel is. Clustered matches can extrapolate poorly. Coverage is not evidence of accuracy. Check the image and independent landmarks.
- Pixel-scale thresholds should suit the image resolution and quality of the clicks. Raising the threshold accepts more bad data. The algorithm cannot guarantee recovery with many outliers or too few nondegenerate samples.
- Only synthetic photos have been tested. The CLI does not preserve EXIF orientation metadata; provide images already oriented as in your coordinate list. No multi-file atomic write guarantee if storage fails mid-export.

## Interview exercise

Open the demo's matches.json and add several mismatched points. Before running it again, predict how the consensus size and threshold affect whether the program accepts the fit. Explain why fitting every point with ordinary least squares can let one bad click distort the entire result, and why forward warping produces holes.

Then implement a test with a withheld landmark (not part of the fit) and measure its error. That checks whether a good inlier residual also predicts geometry away from the fitted clicks.
