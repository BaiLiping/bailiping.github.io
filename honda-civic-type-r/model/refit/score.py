"""Measure the closed FK8 mesh against Honda's studio silhouettes.

python score.py path/to/model.glb --out /tmp/overlays
Requires fk8.py dependencies, OpenCV, and a C99 compiler. Frame numbers are
zero-based. Magenta means Honda only. Green means model only. The cyan contour
below the comparison region shows the model boundary for manual inspection.

Honda's WebPs have the dark floor shadow baked into RGB. To avoid scoring the
shadow as bodywork, measure only the outer silhouette above row 680 on each
1920x1080 image. This is a fixed crop for both input and output meshes.
"""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from fk8 import load

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[1]
CAMS = json.loads((HERE.parent / 'cameras.json').read_text())
WIDTH, HEIGHT = 1920, 1080
CUTOFF = 680


def compile_draw():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / 'raster.so'
        subprocess.run(['cc', '-shared', '-fPIC', '-O3', '-std=c99', str(HERE / 'raster.c'),
                        '-lm', '-o', str(lib)], check=True)
        draw = ctypes.CDLL(str(lib)).draw
    draw.restype = None
    arr = np.ctypeslib.ndpointer
    draw.argtypes = [arr(np.float64, 2, flags='C'), arr(np.int32, 2, flags='C'),
                     ctypes.c_int, ctypes.c_int, arr(np.float32, 2, flags='C'),
                     arr(np.int32, 2, flags='C'), ctypes.c_int, ctypes.c_int]
    draw.restype = None
    return draw


def raster(parts, camera, draw):
    """Render a part-index buffer and reciprocal camera depth in inverse mm."""
    depth = np.zeros((HEIGHT, WIDTH), np.float32)
    ids = np.full((HEIGHT, WIDTH), -1, np.int32)
    p = np.array(camera['K']) @ np.array(camera['R'])
    center = np.array(camera['C']) * 1000
    for i, part in enumerate(parts):
        if not len(part.f):
            continue
        uvz = (part.v - center) @ p.T
        faces = np.ascontiguousarray(part.f, np.int32)
        if faces.shape != (len(faces), 3) or faces.min() < 0 or faces.max() >= len(uvz):
            raise ValueError(f'Invalid indices for {part.name}')
        if np.any(uvz[:, 2] <= 0) or not np.isfinite(uvz).all():
            raise ValueError(f'Invalid projection for {part.name}')
        uvz[:, 2] = 1.0 / uvz[:, 2]
        uvz[:, :2] *= uvz[:, 2:]
        draw(uvz, faces, len(faces), i, depth, ids, WIDTH, HEIGHT)
    return depth, ids


def outer(mask):
    """Fill holes before cropping so the crop line never counts as a boundary."""
    contours, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv.contourArea)
    filled = cv.drawContours(np.zeros_like(mask, np.uint8), [contour], -1, 1, -1)
    return filled[:CUTOFF].astype(bool), contour[:, 0]


def score(parts, view, draw, out=None):
    key = f'view-{view:02d}'
    _, ids = raster(parts, CAMS[key]['solved_m'], draw)
    image = cv.imread(str(SITE / 'civic-views' / f'{key}.webp'))
    if image is None or image.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f'Expected a {WIDTH}x{HEIGHT} reference for {key}')
    model, m = outer(ids >= 0)
    photo, h = outer(image.min(axis=2) < 175)
    if out:
        diff = image.copy()
        diff[:CUTOFF][photo & ~model] = (230, 0, 230)
        diff[:CUTOFF][model & ~photo] = (0, 255, 0)
        x, y = m[m[:, 1] >= CUTOFF].T
        diff[y, x] = (255, 255, 0)
        cv.imwrite(str(out / f'{key}.png'), diff[360:780, 400:1520])
    d = np.r_[cKDTree(h).query(m[m[:, 1] < CUTOFF])[0],
              cKDTree(m).query(h[h[:, 1] < CUTOFF])[0]]
    return ((model & photo).sum() / (model | photo).sum(), d.mean(), np.percentile(d, 95))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path)
    parser.add_argument('--out', type=Path, help='Overlay image directory')
    parser.add_argument('--views', type=int, nargs='+', default=range(36))
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
    parts = load(args.glb)
    draw = compile_draw()
    cv.setNumThreads(1)
    rows = []
    print(f'Outer silhouette above row {CUTOFF} (floor shadow excluded)')
    for view in args.views:
        row = score(parts, view, draw, args.out)
        rows.append(row)
        print(f'{view:02d} IoU {row[0]:.5f} mean {row[1]:.3f} px p95 {row[2]:.2f} px', flush=True)
    iou, mean, p95 = np.mean(rows, axis=0)
    print(f'Mean of {len(rows)} views: IoU {iou:.5f} mean {mean:.3f} px p95 {p95:.2f} px')
