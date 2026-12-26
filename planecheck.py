"""Robust registration of a flat object photographed from two viewpoints."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

MAX_POINTS = 250
MAX_PIXELS = 16_000_000
MAX_ITERATIONS = 5000
EPS = 1e-10


class GeometryError(ValueError):
    """Inputs cannot support a stable planar mapping."""


@dataclass
class Fit:
    matrix: np.ndarray
    errors: np.ndarray
    inliers: np.ndarray
    candidates: int


def points(value):
    # Reject booleans, numeric strings, NaN/Inf, and malformed coordinates.
    if not isinstance(value, (list, tuple)) or not 4 <= len(value) <= MAX_POINTS:
        raise GeometryError(f"provide 4–{MAX_POINTS} coordinate pairs")
    for p in value:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or any(
            type(v) not in (int, float) for v in p
        ):
            raise GeometryError("coordinates must be [x, y] numbers")
    try:
        a = np.asarray(value, dtype=np.float64)
    except (ValueError, OverflowError) as exc:
        raise GeometryError("invalid coordinates") from exc
    if not np.isfinite(a).all() or np.max(abs(a)) > 1e7:
        raise GeometryError("coordinates outside supported finite range")
    return a


def normalize(p):
    center = p.mean(axis=0)
    q = p - center
    singular = np.linalg.svd(q, compute_uv=False)
    if singular[0] < EPS or singular[-1] / singular[0] < 1e-3:
        raise GeometryError("points are coincident or nearly collinear")
    scale = np.sqrt(2) / np.sqrt(np.mean(np.sum(q*q, axis=1)))
    transform = np.array([[scale, 0, -scale*center[0]],
                          [0, scale, -scale*center[1]], [0, 0, 1]])
    return q*scale, transform


def estimate(source, target):
    """Normalized direct linear transform; x' ~ Hx."""
    if len(source) < 4 or len(source) != len(target):
        raise GeometryError("at least four paired points are required")
    src, ts = normalize(source)
    dst, td = normalize(target)
    a = np.zeros((2*len(src), 9))
    x, y = src.T
    u, v = dst.T
    a[0::2, :3] = np.column_stack((-x, -y, -np.ones(len(x))))
    a[1::2, 3:6] = a[0::2, :3]
    a[0::2, 6:] = np.column_stack((x*u, y*u, u))
    a[1::2, 6:] = np.column_stack((x*v, y*v, v))
    # Full Vh only for the 8x9 minimal system; otherwise avoid a large U.
    _, sv, vh = np.linalg.svd(a, full_matrices=len(src) == 4)
    # A stable solution requires at least eight substantial singular values.
    if sv[7] / sv[0] < 1e-6:
        raise GeometryError("correspondences do not constrain a homography")
    hn = vh[-1].reshape(3, 3)
    if np.linalg.cond(hn) > 1e6:
        raise GeometryError("ill-conditioned normalized transform")
    h = np.linalg.solve(td, hn @ ts)
    h /= np.linalg.norm(h)
    # Stable sign for reproducible serialization; H is homogeneous.
    if h.flat[np.argmax(abs(h))] < 0:
        h = -h
    return h


def project(matrix, p):
    q = np.column_stack((p, np.ones(len(p)))) @ matrix.T
    denom = q[:, 2]
    # Relative test to avoid treating homogeneous scale as geometry.
    scale = np.linalg.norm(matrix[2]) * np.linalg.norm(
        np.column_stack((p, np.ones(len(p)))), axis=1)
    valid = np.isfinite(q).all(axis=1) & (abs(denom) > EPS*scale)
    result = np.full((len(p), 2), np.nan)
    result[valid] = q[valid, :2] / denom[valid, None]
    return result


def errors(matrix, source, target):
    q = project(matrix, source)
    e = np.linalg.norm(q-target, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def samples(n, count, seed):
    total = math.comb(n, 4)
    if total <= count:
        yield from itertools.combinations(range(n), 4)
        return
    rng = np.random.default_rng(seed)
    seen = set()
    # A bounded attempt budget avoids unbounded retries near exhaustion.
    for _ in range(count * 20):
        sample = tuple(sorted(rng.choice(n, 4, replace=False).tolist()))
        if sample in seen:
            continue
        seen.add(sample)
        yield sample
        if len(seen) == count:
            return


def robust_fit(source, target, threshold=2.5, iterations=512, seed=7,
               min_fraction=.6):
    if len(source) != len(target) or len(source) < 6:
        raise GeometryError("provide at least six correspondences for robust fitting")
    if len(source) > MAX_POINTS or not (0 < threshold <= 100):
        raise GeometryError("invalid point count or threshold")
    if type(iterations) != int or not 1 <= iterations <= MAX_ITERATIONS:
        raise GeometryError("invalid iteration count")
    if not 0.5 < min_fraction <= 1:
        raise GeometryError("min_fraction must exceed 0.5 and be at most 1")
    if len(np.unique(source, axis=0)) != len(source) or len(np.unique(target, axis=0)) != len(target):
        raise GeometryError("duplicate correspondences are ambiguous")
    normalize(source)
    normalize(target)
    needed = max(6, math.ceil(len(source)*min_fraction))
    best = None
    best_score = (-1, -np.inf)
    attempted = 0
    for ix in samples(len(source), iterations, seed):
        attempted += 1
        try:
            h = estimate(source[list(ix)], target[list(ix)])
        except (GeometryError, np.linalg.LinAlgError):
            continue
        e = errors(h, source, target)
        mask = e <= threshold
        n = int(mask.sum())
        if n == 0:
            continue
        # More consensus points first, then smaller squared inlier residual.
        score = (n, -float(np.sum(e[mask]**2)))
        if score > best_score:
            best = mask
            best_score = score
    if best is None or best.sum() < needed:
        raise GeometryError(f"no model with the required {needed} inliers")
    # Refit on the consensus, then re-evaluate; never report stale inlier labels.
    mask = best
    for _ in range(12):
        h = estimate(source[mask], target[mask])
        e = errors(h, source, target)
        nxt = e <= threshold
        if nxt.sum() < needed:
            raise GeometryError("consensus lost after refitting")
        if np.array_equal(nxt, mask):
            return Fit(h, e, mask, attempted)
        mask = nxt
    raise GeometryError("consensus did not stabilize; inspect the point matches")


def size(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
        any(type(v) != int or v < 2 for v in value) or value[0]*value[1] > MAX_PIXELS):
        raise GeometryError(f"invalid dimensions (limit {MAX_PIXELS:,} pixels)")
    return tuple(value)


def check_bounds(p, wh):
    if ((p < 0).any() or (p[:, 0] > wh[0]-1).any() or
        (p[:, 1] > wh[1]-1).any()):
        raise GeometryError("point outside declared image bounds")


def inverse_for_canvas(h, wh):
    try:
        inv = np.linalg.inv(h)
    except np.linalg.LinAlgError as exc:
        raise GeometryError("singular mapping") from exc
    w, height = wh
    corners = np.array([[0, 0], [w-1, 0], [0, height-1], [w-1, height-1]])
    d = np.column_stack((corners, np.ones(4))) @ inv[2]
    # A projective horizon crossing the output rectangle means extrapolation
    # approaches infinity. Check sign and relative denominator at all corners.
    if (np.sign(d) != np.sign(d[0])).any() or np.min(abs(d)) < EPS*np.max(abs(d)):
        raise GeometryError("projective horizon intersects the output canvas")
    return inv


def warp(image, h, wh):
    """Inverse map integer pixel centers, bilinear RGB, transparent outside."""
    inv = inverse_for_canvas(h, wh)
    w, height = wh
    src = np.asarray(image.convert("RGB"), dtype=np.float64)
    sh, sw = src.shape[:2]
    out = np.zeros((height, w, 4), dtype=np.uint8)
    # Bound temporary allocations by row tiles.
    tile = max(1, min(128, 200000 // w))
    for start in range(0, height, tile):
        stop = min(height, start+tile)
        yy, xx = np.mgrid[start:stop, :w]
        p = np.column_stack((xx.ravel(), yy.ravel()))
        q = project(inv, p)
        # Snap roundoff near an integer border before checking bounds.
        keep = (np.isfinite(q).all(axis=1) &
                (q[:, 0] >= -1e-7) & (q[:, 0] <= sw-1+1e-7) &
                (q[:, 1] >= -1e-7) & (q[:, 1] <= sh-1+1e-7))
        r = q[keep]
        rx, ry = np.clip(r[:, 0], 0, sw-1), np.clip(r[:, 1], 0, sh-1)
        x0, y0 = np.floor(rx).astype(int), np.floor(ry).astype(int)
        x1, y1 = np.minimum(x0+1, sw-1), np.minimum(y0+1, sh-1)
        dx, dy = (rx-x0)[:, None], (ry-y0)[:, None]
        rgb = ((1-dy)*((1-dx)*src[y0, x0]+dx*src[y0, x1]) +
               dy*((1-dx)*src[y1, x0]+dx*src[y1, x1]))
        block = out[start:stop].reshape(-1, 4)
        block[keep, :3] = np.rint(rgb).clip(0,255).astype(np.uint8)
        block[keep, 3] = 255
    return Image.fromarray(out)


def read_spec(path):
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, dict):
        raise GeometryError("spec must be a JSON object")
    expected = {"source_size", "target_size", "source", "target"}
    if set(spec) != expected:
        raise GeometryError("spec must contain source_size, target_size, source, target")
    src, dst = points(spec["source"]), points(spec["target"])
    sw, tw = size(spec["source_size"]), size(spec["target_size"])
    check_bounds(src, sw)
    check_bounds(dst, tw)
    return src, dst, sw, tw


def report(fit, source, target, wh, threshold, coverage):
    inliers = fit.inliers
    # Forward error in target pixels. Reverse error is provided separately.
    reverse = errors(np.linalg.inv(fit.matrix), target, source)[inliers]
    return {
        "source_to_target": fit.matrix.tolist(),
        "inliers": np.flatnonzero(inliers).tolist(),
        "outliers": np.flatnonzero(~inliers).tolist(),
        "forward_error_px": [float(e) if np.isfinite(e) else None for e in fit.errors],
        "inlier_rms_target_px": float(np.sqrt(np.mean(fit.errors[inliers]**2))),
        "inlier_rms_source_px": float(np.sqrt(np.mean(reverse**2))),
        "threshold_target_px": threshold,
        "output_size": list(wh),
        "coverage_fraction": coverage,
        "candidates": fit.candidates,
    }


def save_registration(spec, photo, out_dir, threshold, iterations, seed):
    src, dst, sw, tw = read_spec(spec)
    fit = robust_fit(src, dst, threshold, iterations, seed)
    with Image.open(photo) as im:
        if im.size != sw or size(im.size) != sw:
            raise GeometryError("image dimensions do not match source_size")
        result = warp(im, fit.matrix, tw)
    coverage = float(np.mean(np.asarray(result)[:, :, 3] == 255))
    if coverage < .05:
        raise GeometryError("less than 5% of canvas maps into the source image")
    data = report(fit, src, dst, tw, threshold, coverage)
    if not np.isfinite(data["inlier_rms_source_px"]):
        raise GeometryError("unstable reverse mapping")
    # Avoid clobbering data: require a new output directory.
    out_dir.mkdir(parents=True, exist_ok=False)
    result.save(out_dir / "registered.png")
    (out_dir / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return data


def demo(directory):
    """Generate a synthetic printed design and a perspective-distorted photo."""
    directory.mkdir(parents=True, exist_ok=False)
    wh = (640, 480)
    image = Image.new("RGB", wh, "#e9e4d3")
    draw = ImageDraw.Draw(image)
    for x in range(20, 640, 40):
        draw.line((x, 0, x, 479), fill="#c2baa1", width=1)
    for y in range(20, 480, 40):
        draw.line((0, y, 639, y), fill="#c2baa1", width=1)
    draw.rounded_rectangle((115, 95, 525, 385), radius=20, fill="#183e54")
    draw.rectangle((145, 125, 495, 355), outline="#efce83", width=6)
    draw.text((285, 222), "SAMPLE", fill="#ffffff")
    # Known camera-like transform: target reference -> source photo.
    h = np.array([[.89, .12, 25], [-.06, .88, 42], [.00019, -.00012, 1.]])
    anchors = np.array([(x, y) for y in (60, 180, 300, 420)
                        for x in (80, 240, 400, 560)], float)
    for i, (x, y) in enumerate(anchors):
        draw.ellipse((x-5, y-5, x+5, y+5), fill="#ee503c")
        draw.text((x+8, y-8), str(i), fill="#1b1c20")
    photo = warp(image, h, wh).convert("RGB")
    actual = project(h, anchors)
    rng = np.random.default_rng(37)
    observed = actual + rng.normal(0, .35, actual.shape)
    # Incorrect correspondences, not a synthetic noise-free success case.
    observed[[3, 10, 14]] = [[330, 82], [90, 330], [250, 180]]
    spec = {
        "source_size": list(wh), "target_size": list(wh),
        "source": observed.tolist(), "target": anchors.tolist(),
    }
    image.save(directory / "reference.png")
    photo.save(directory / "photo.png")
    (directory / "matches.json").write_text(json.dumps(spec, indent=2)+"\n")
    return save_registration(directory/"matches.json", directory/"photo.png",
                             directory/"result", 2.5, 512, 7)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="create synthetic inputs and rectify them")
    p.add_argument("directory", type=Path)
    p = sub.add_parser("register", help="rectify an image from paired coordinates")
    p.add_argument("image", type=Path)
    p.add_argument("matches", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threshold", type=float, default=2.5)
    p.add_argument("--iterations", type=int, default=512)
    p.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = demo(args.directory)
        else:
            result = save_registration(args.matches, args.image, args.output,
                                       args.threshold, args.iterations, args.seed)
    except (ValueError, OSError, np.linalg.LinAlgError, OverflowError) as exc:
        print(f"planecheck: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
